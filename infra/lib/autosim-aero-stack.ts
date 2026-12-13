import * as path from 'path';
import * as cdk from 'aws-cdk-lib';
import { Duration, RemovalPolicy, Size } from 'aws-cdk-lib';
import * as batch from 'aws-cdk-lib/aws-batch';
import * as codebuild from 'aws-cdk-lib/aws-codebuild';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as ecr from 'aws-cdk-lib/aws-ecr';
import * as ecs from 'aws-cdk-lib/aws-ecs';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as kms from 'aws-cdk-lib/aws-kms';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as s3assets from 'aws-cdk-lib/aws-s3-assets';
import * as sfn from 'aws-cdk-lib/aws-stepfunctions';
import * as tasks from 'aws-cdk-lib/aws-stepfunctions-tasks';
import * as cr from 'aws-cdk-lib/custom-resources';
import { Construct } from 'constructs';

export interface AutoSimAeroStackProps extends cdk.StackProps {
  readonly projectName: string;
  /** Bedrock inference profile used by Claude Code, e.g. global.anthropic.claude-opus-5-5 or jp.anthropic.claude-opus-5-5. */
  readonly bedrockInferenceProfileId: string;
  /** Upper bound of the Fargate Spot vCPUs used by the CFD sweep. */
  readonly maxSolverVcpus: number;
  /** Keep the data bucket and the encryption key when the stack is deleted. */
  readonly retainData: boolean;
  /** Extra inference profiles the experiment's AutoSim searches may use (plan §6.1). */
  readonly experimentProfileIds: string[];
  /** Upper bound of the GPU instances' vCPUs (EC2 quota for G instances). */
  readonly maxGpuVcpus: number;
}

const REPO_ROOT = path.join(__dirname, '..', '..');

export class AutoSimAeroStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: AutoSimAeroStackProps) {
    super(scope, id, props);
    const { region, account } = this;
    const name = props.projectName;
    const dataRemoval = props.retainData ? RemovalPolicy.RETAIN : RemovalPolicy.DESTROY;

    // ---------------------------------------------------------------- Encryption
    const key = new kms.Key(this, 'DataKey', {
      alias: `alias/${name}-data`,
      description: `${name}: S3, ECR, CloudWatch Logs, Step Functions`,
      enableKeyRotation: true,
      removalPolicy: dataRemoval,
    });
    key.addToResourcePolicy(new iam.PolicyStatement({
      sid: 'AllowCloudWatchLogsInThisAccount',
      principals: [new iam.ServicePrincipal(`logs.${region}.amazonaws.com`)],
      actions: ['kms:Encrypt*', 'kms:Decrypt*', 'kms:ReEncrypt*', 'kms:GenerateDataKey*', 'kms:Describe*'],
      resources: ['*'],
      conditions: { ArnLike: { 'kms:EncryptionContext:aws:logs:arn': `arn:aws:logs:${region}:${account}:log-group:*` } },
    }));
    const logGroup = (id: string, logGroupName: string) => new logs.LogGroup(this, id, {
      logGroupName,
      encryptionKey: key,
      retention: logs.RetentionDays.THREE_MONTHS,
      removalPolicy: RemovalPolicy.DESTROY,
    });

    // ---------------------------------------------------------------- Storage
    const accessLogs = new s3.Bucket(this, 'AccessLogBucket', {
      encryption: s3.BucketEncryption.S3_MANAGED, // S3 server access logs cannot target SSE-KMS buckets
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      objectOwnership: s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
      enforceSSL: true,
      minimumTLSVersion: 1.2,
      versioned: true,
      lifecycleRules: [{ expiration: Duration.days(365), noncurrentVersionExpiration: Duration.days(30) }],
      removalPolicy: dataRemoval,
      autoDeleteObjects: !props.retainData,
    });
    const dataBucket = new s3.Bucket(this, 'DataBucket', {
      encryption: s3.BucketEncryption.KMS,
      encryptionKey: key,
      bucketKeyEnabled: true,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      objectOwnership: s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
      enforceSSL: true,
      minimumTLSVersion: 1.2,
      versioned: true,
      serverAccessLogsBucket: accessLogs,
      serverAccessLogsPrefix: 'data-bucket/',
      lifecycleRules: [{ noncurrentVersionExpiration: Duration.days(90), abortIncompleteMultipartUploadAfter: Duration.days(7) }],
      removalPolicy: dataRemoval,
      autoDeleteObjects: !props.retainData,
    });

    // ---------------------------------------------------------------- Network: isolated, no Internet path
    const vpc = new ec2.Vpc(this, 'Vpc', {
      ipAddresses: ec2.IpAddresses.cidr('10.40.0.0/16'),
      maxAzs: 2,
      natGateways: 0,
      subnetConfiguration: [{ name: 'isolated', subnetType: ec2.SubnetType.PRIVATE_ISOLATED, cidrMask: 22 }],
      flowLogs: {
        all: { destination: ec2.FlowLogDestination.toCloudWatchLogs(logGroup('FlowLogs', `/${name}/vpc-flow-logs`)), trafficType: ec2.FlowLogTrafficType.ALL },
      },
    });
    const isolated = { subnetType: ec2.SubnetType.PRIVATE_ISOLATED };
    const endpointSg = new ec2.SecurityGroup(this, 'EndpointSg', { vpc, allowAllOutbound: false, description: 'Interface VPC endpoints: HTTPS from the VPC only' });
    const workloadSg = new ec2.SecurityGroup(this, 'BatchWorkloadSg', { vpc, allowAllOutbound: false, description: 'Batch jobs: HTTPS to VPC endpoints and S3 only' });
    endpointSg.addIngressRule(workloadSg, ec2.Port.tcp(443), 'HTTPS from Batch workloads only');

    // Bedrock: each inference profile and the foundation models it routes to.
    // Global profile: source-Region model + Region-less global model (aws:RequestedRegion "unspecified").
    // Geographic profiles (jp., us., ...) route inside their geography, so the model ARN keeps a Region wildcard.
    const invokeActions = ['bedrock:InvokeModel', 'bedrock:InvokeModelWithResponseStream'];
    // A geographic profile outside this Region (e.g. us.*) is written "<region>/<profile-id>" in context.
    const splitProfile = (spec: string) => (spec.includes('/') ? spec.split('/') as [string, string] : [region, spec]);
    const profileArnOf = (spec: string) => {
      const [home, id] = splitProfile(spec);
      return `arn:aws:bedrock:${home}:${account}:inference-profile/${id}`;
    };
    const bedrockAccess = (spec: string, sid: string) => {
      const arn = profileArnOf(spec);
      const id = splitProfile(spec)[1];
      const model = id.replace(/^(global|us|eu|apac|jp|au|ca|us-gov)\./, '');
      const isGlobal = id.startsWith('global.');
      const viaProfile = { 'bedrock:InferenceProfileArn': arn };
      return [
        new iam.PolicyStatement({ sid: `${sid}Profile`, actions: invokeActions, resources: [arn] }),
        new iam.PolicyStatement({
          sid: `${sid}RegionalModel`, actions: invokeActions,
          resources: [`arn:aws:bedrock:${isGlobal ? region : '*'}::foundation-model/${model}`],
          conditions: { StringEquals: viaProfile },
        }),
        ...(isGlobal ? [new iam.PolicyStatement({
          sid: `${sid}GlobalModel`, actions: invokeActions,
          resources: [`arn:aws:bedrock:::foundation-model/${model}`],
          conditions: { StringEquals: { ...viaProfile, 'aws:RequestedRegion': 'unspecified' } },
        })] : []),
      ];
    };
    const profileId = props.bedrockInferenceProfileId;
    const profileArn = profileArnOf(profileId);
    const bedrockStatements = bedrockAccess(profileId, 'Invoke');
    const experimentProfiles = props.experimentProfileIds.filter((id) => id !== profileId);
    const remoteRegions = [...new Set(experimentProfiles.filter((spec) => spec.includes('/')).map((spec) => spec.split('/')[0]))];
    const experimentBedrock = experimentProfiles.flatMap((id, n) => bedrockAccess(id, `Experiment${n}`));
    // Codex calls Bedrock's OpenAI-compatible Responses API, which also authorizes the account's default project.
    if (props.experimentProfileIds.some((id) => id.includes('.openai.'))) {
      experimentBedrock.push(new iam.PolicyStatement({
        sid: 'ExperimentDefaultProject', actions: invokeActions,
        resources: [`arn:aws:bedrock:${region}:${account}:project/default`],
      }));
    }

    const s3Endpoint = vpc.addGatewayEndpoint('S3Endpoint', { service: ec2.GatewayVpcEndpointAwsService.S3, subnets: [isolated] });
    s3Endpoint.addToPolicy(new iam.PolicyStatement({
      sid: 'ProjectDataOnly', principals: [new iam.AnyPrincipal()],
      actions: ['s3:GetObject', 's3:PutObject', 's3:ListBucket', 's3:AbortMultipartUpload', 's3:GetBucketLocation'],
      resources: [dataBucket.bucketArn, dataBucket.arnForObjects('*')],
    }));
    s3Endpoint.addToPolicy(new iam.PolicyStatement({
      sid: 'EcrImageLayers', principals: [new iam.AnyPrincipal()],
      actions: ['s3:GetObject'], resources: [`arn:aws:s3:::prod-${region}-starport-layer-bucket/*`],
    }));
    const interfaceEndpoint = (id: string, service: ec2.InterfaceVpcEndpointAwsService) =>
      vpc.addInterfaceEndpoint(id, { service, subnets: isolated, securityGroups: [endpointSg], privateDnsEnabled: true, open: false });
    interfaceEndpoint('EcrApiEndpoint', ec2.InterfaceVpcEndpointAwsService.ECR);
    interfaceEndpoint('EcrDockerEndpoint', ec2.InterfaceVpcEndpointAwsService.ECR_DOCKER);
    interfaceEndpoint('LogsEndpoint', ec2.InterfaceVpcEndpointAwsService.CLOUDWATCH_LOGS);
    const bedrockEndpoint = interfaceEndpoint('BedrockRuntimeEndpoint', ec2.InterfaceVpcEndpointAwsService.BEDROCK_RUNTIME);
    // Cross-Region PrivateLink to bedrock-runtime in each remote profile Region (traffic stays on the AWS network).
    const remoteBedrockEndpoints = remoteRegions.map((remote) => vpc.addInterfaceEndpoint(`BedrockRuntime-${remote}`, {
      service: new ec2.InterfaceVpcEndpointService(`com.amazonaws.${remote}.bedrock-runtime`, 443),
      serviceRegion: remote, subnets: isolated, securityGroups: [endpointSg], privateDnsEnabled: true, open: false,
    }));
    for (const endpoint of [bedrockEndpoint, ...remoteBedrockEndpoints]) {
      for (const statement of [...bedrockStatements, ...experimentBedrock]) {
        endpoint.addToPolicy(statement.copy({ principals: [new iam.AnyPrincipal()] }));
      }
    }

    // Workloads may talk HTTPS to the endpoints and to S3 (gateway prefix list) only.
    const s3PrefixList = new cr.AwsCustomResource(this, 'S3PrefixListLookup', {
      onUpdate: {
        service: 'EC2', action: 'describePrefixLists',
        parameters: { Filters: [{ Name: 'prefix-list-name', Values: [`com.amazonaws.${region}.s3`] }] },
        physicalResourceId: cr.PhysicalResourceId.of(`s3-prefix-list-${region}`),
        outputPaths: ['PrefixLists.0.PrefixListId'],
      },
      policy: cr.AwsCustomResourcePolicy.fromStatements([new iam.PolicyStatement({ actions: ['ec2:DescribePrefixLists'], resources: ['*'] })]),
      installLatestAwsSdk: false,
    });
    workloadSg.addEgressRule(endpointSg, ec2.Port.tcp(443), 'VPC interface endpoints');
    workloadSg.addEgressRule(ec2.Peer.prefixList(s3PrefixList.getResponseField('PrefixLists.0.PrefixListId')), ec2.Port.tcp(443), 'S3 gateway endpoint');

    // ---------------------------------------------------------------- Container images (built in CodeBuild, no local Docker needed)
    const repository = (id: string, repositoryName: string) => new ecr.Repository(this, id, {
      repositoryName,
      imageScanOnPush: true,
      imageTagMutability: ecr.TagMutability.IMMUTABLE,
      encryption: ecr.RepositoryEncryption.KMS,
      encryptionKey: key,
      lifecycleRules: [{ maxImageCount: 10 }],
      removalPolicy: RemovalPolicy.DESTROY,
      emptyOnDelete: true,
    });
    const solverRepo = repository('SolverRepo', `${name}/cfd-solver`);
    const runnerRepo = repository('RunnerRepo', `${name}/autosim-runner`);
    const toolsRepo = repository('ExpToolsRepo', `${name}/exp-tools`);
    const nnRepo = repository('NnRepo', `${name}/nn`);
    const xlbRepo = repository('XlbRepo', `${name}/xlb`);

    const source = new s3assets.Asset(this, 'ContainerSource', {
      path: REPO_ROOT,
      exclude: ['*', '!sim', '!sim/**', '!containers', '!containers/**', '!exp', '!exp/**', '!exp_nn', '!exp_nn/**',
        '!exp_autosim', '!exp_autosim/**', '!sim_xlb', '!sim_xlb/**', '**/.venv', '**/.pytest_cache',
        'sim/.venv', 'sim/.verify', 'sim/.pytest_cache', '**/__pycache__', '**/*.pyc'],
    });
    const imageTag = source.assetHash.slice(0, 24);
    const buildLogs = logGroup('ImageBuildLogs', `/${name}/codebuild/images`);
    const imageBuild = new codebuild.Project(this, 'ImageBuild', {
      description: 'Builds the CFD solver and AutoSim runner images for linux/arm64',
      source: codebuild.Source.s3({ bucket: source.bucket, path: source.s3ObjectKey }),
      environment: {
        buildImage: codebuild.LinuxArmBuildImage.AMAZON_LINUX_2023_STANDARD_3_0,
        computeType: codebuild.ComputeType.LARGE,
        privileged: true, // required by docker build; the build runs outside the workload VPC
      },
      encryptionKey: key,
      timeout: Duration.minutes(45),
      logging: { cloudWatch: { logGroup: buildLogs } },
      environmentVariables: {
        REGISTRY: { value: `${account}.dkr.ecr.${region}.amazonaws.com` },
        SOLVER_REPO: { value: solverRepo.repositoryName },
        RUNNER_REPO: { value: runnerRepo.repositoryName },
        TOOLS_REPO: { value: toolsRepo.repositoryName },
      },
      buildSpec: codebuild.BuildSpec.fromObject({
        version: '0.2',
        phases: { build: { commands: ['bash containers/build-images.sh'] } },
      }),
    });
    solverRepo.grantPullPush(imageBuild);
    runnerRepo.grantPullPush(imageBuild);
    imageBuild.addToRolePolicy(new iam.PolicyStatement({ actions: ['ecr:DescribeImages'], resources: [solverRepo.repositoryArn, runnerRepo.repositoryArn] }));
    source.grantRead(imageBuild);

    const handlerProps = {
      runtime: lambda.Runtime.PYTHON_3_14,
      architecture: lambda.Architecture.ARM_64,
      handler: 'index.on_event',
      code: lambda.Code.fromAsset(path.join(__dirname, '..', 'lambda', 'image_build')),
      timeout: Duration.minutes(1),
      environment: { PROJECT_NAME: imageBuild.projectName },
    };
    const onEvent = new lambda.Function(this, 'ImageBuildStart', { ...handlerProps, logGroup: logGroup('ImageBuildStartLogs', `/${name}/lambda/image-build-start`) });
    const isComplete = new lambda.Function(this, 'ImageBuildPoll', { ...handlerProps, handler: 'index.is_complete', logGroup: logGroup('ImageBuildPollLogs', `/${name}/lambda/image-build-poll`) });
    onEvent.addToRolePolicy(new iam.PolicyStatement({ actions: ['codebuild:StartBuild'], resources: [imageBuild.projectArn] }));
    isComplete.addToRolePolicy(new iam.PolicyStatement({ actions: ['codebuild:BatchGetBuilds'], resources: [imageBuild.projectArn] }));
    const provider = new cr.Provider(this, 'ImageBuildProvider', {
      onEventHandler: onEvent,
      isCompleteHandler: isComplete,
      queryInterval: Duration.seconds(30),
      totalTimeout: Duration.minutes(50),
      logGroup: logGroup('ImageBuildProviderLogs', `/${name}/lambda/image-build-provider`),
    });
    const images = new cdk.CustomResource(this, 'Images', { serviceToken: provider.serviceToken, properties: { ImageTag: imageTag } });

    // ---------------------------------------------------------------- AWS Batch (Fargate, arm64)
    const jobLogs = logGroup('BatchJobLogs', `/${name}/batch`);
    const executionRole = new iam.Role(this, 'BatchExecutionRole', {
      assumedBy: new iam.ServicePrincipal('ecs-tasks.amazonaws.com'),
      description: 'Pulls images from ECR and writes container logs',
    });
    solverRepo.grantPull(executionRole);
    runnerRepo.grantPull(executionRole);
    key.grantDecrypt(executionRole);
    jobLogs.grantWrite(executionRole);

    const solverRole = new iam.Role(this, 'SolverJobRole', {
      assumedBy: new iam.ServicePrincipal('ecs-tasks.amazonaws.com'),
      description: 'CFD solver: writes scenario results to runs/*/scenarios/ only',
    });
    dataBucket.grantPut(solverRole, 'runs/*/scenarios/*');

    const runnerRole = new iam.Role(this, 'AutoSimJobRole', {
      assumedBy: new iam.ServicePrincipal('ecs-tasks.amazonaws.com'),
      description: 'AutoSim + Claude Code: reads scenarios, writes dataset and results, invokes one Bedrock inference profile',
    });
    dataBucket.grantRead(runnerRole, 'runs/*');
    dataBucket.grantPut(runnerRole, 'runs/*/dataset/*');
    dataBucket.grantPut(runnerRole, 'runs/*/autosim/*');
    bedrockStatements.forEach((statement) => runnerRole.addToPolicy(statement));

    const network = { vpc, vpcSubnets: isolated, securityGroups: [workloadSg] };
    // Fargate CE limits cannot be updated in place: a new logical ID replaces the CE when they change.
    const spotEnv = new batch.FargateComputeEnvironment(this, `SolverSpotEnv${props.maxSolverVcpus}`, { ...network, spot: true, maxvCpus: props.maxSolverVcpus });
    const onDemandEnv = new batch.FargateComputeEnvironment(this, 'AutoSimEnv256', { ...network, spot: false, maxvCpus: 256 });
    const solverQueue = new batch.JobQueue(this, 'SolverQueue', { computeEnvironments: [{ computeEnvironment: spotEnv, order: 1 }], priority: 10 });
    const autosimQueue = new batch.JobQueue(this, 'AutoSimQueue', { computeEnvironments: [{ computeEnvironment: onDemandEnv, order: 1 }], priority: 10 });

    const common = {
      executionRole,
      fargateCpuArchitecture: ecs.CpuArchitecture.ARM64,
      fargateOperatingSystemFamily: ecs.OperatingSystemFamily.LINUX,
      fargatePlatformVersion: ecs.FargatePlatformVersion.LATEST,
      assignPublicIp: false,
      user: '1001',
    };
    const solverJob = new batch.EcsJobDefinition(this, 'SolverJobDef', {
      container: new batch.EcsFargateContainerDefinition(this, 'SolverContainer', {
        ...common,
        image: ecs.ContainerImage.fromEcrRepository(solverRepo, imageTag),
        cpu: 2,
        memory: Size.gibibytes(4),
        jobRole: solverRole,
        environment: { DATA_BUCKET: dataBucket.bucketName, OMP_NUM_THREADS: '2' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'cfd-solver' }),
      }),
      timeout: Duration.minutes(30),
      retryAttempts: 3,
      retryStrategies: [
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
        // Fargate Spot interruption (ECS stoppedReason)
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.custom({ onStatusReason: 'Your Spot Task was interrupted*' })),
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.custom({ onStatusReason: 'ResourceInitializationError*' })),
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.CANNOT_PULL_CONTAINER),
        batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom({ onExitCode: '*' })),
      ],
      propagateTags: true,
    });
    const runnerJob = new batch.EcsJobDefinition(this, 'AutoSimJobDef', {
      container: new batch.EcsFargateContainerDefinition(this, 'AutoSimContainer', {
        ...common,
        image: ecs.ContainerImage.fromEcrRepository(runnerRepo, imageTag),
        cpu: 8,
        memory: Size.gibibytes(16),
        ephemeralStorageSize: Size.gibibytes(60),
        jobRole: runnerRole,
        environment: {
          DATA_BUCKET: dataBucket.bucketName,
          BEDROCK_MODEL_ID: profileId,
          AWS_REGION: region,
          AUTOSIM_EVAL_CONCURRENCY: '6',
        },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'autosim' }),
      }),
      timeout: Duration.hours(12),
      retryAttempts: 1,
      propagateTags: true,
    });
    solverJob.node.addDependency(images);
    runnerJob.node.addDependency(images);

    // ================================================================ Experiment (docs/experiment-plan.md)
    // S3 layout: exp/<exp-id>/{data,inputs,autosim,nn,pred,metrics,report}/...  (interface: docs/exp/interface.md)
    // Trust boundary: only the tools role reads truth splits beyond train_pool/val; searches and models never do.
    [toolsRepo, nnRepo].forEach((repo) => { repo.grantPull(executionRole); repo.grantPullPush(imageBuild); });
    imageBuild.addToRolePolicy(new iam.PolicyStatement({ actions: ['ecr:DescribeImages'], resources: [toolsRepo.repositoryArn] }));

    // x86_64 build for the CUDA image (the main build project is arm64).
    const nnBuild = new codebuild.Project(this, 'NnImageBuild', {
      description: 'Builds the CUDA PyTorch image for linux/amd64 GPU jobs',
      source: codebuild.Source.s3({ bucket: source.bucket, path: source.s3ObjectKey }),
      environment: { buildImage: codebuild.LinuxBuildImage.AMAZON_LINUX_2_5, computeType: codebuild.ComputeType.LARGE, privileged: true },
      encryptionKey: key,
      timeout: Duration.minutes(60),
      logging: { cloudWatch: { logGroup: buildLogs } },
      environmentVariables: {
        REGISTRY: { value: `${account}.dkr.ecr.${region}.amazonaws.com` },
        NN_REPO: { value: nnRepo.repositoryName },
        XLB_REPO: { value: xlbRepo.repositoryName },
      },
      buildSpec: codebuild.BuildSpec.fromObject({ version: '0.2', phases: { build: { commands: ['bash containers/build-nn-image.sh'] } } }),
    });
    [nnRepo, xlbRepo].forEach((repo) => { repo.grantPullPush(nnBuild); repo.grantPull(executionRole); });
    nnBuild.addToRolePolicy(new iam.PolicyStatement({ actions: ['ecr:DescribeImages'], resources: [nnRepo.repositoryArn, xlbRepo.repositoryArn] }));
    source.grantRead(nnBuild);
    for (const fn of [onEvent, isComplete]) {
      fn.addToRolePolicy(new iam.PolicyStatement({ actions: ['codebuild:StartBuild', 'codebuild:BatchGetBuilds'], resources: [nnBuild.projectArn] }));
    }
    const nnImages = new cdk.CustomResource(this, 'NnImages', {
      serviceToken: provider.serviceToken, properties: { ImageTag: imageTag, ProjectName: nnBuild.projectName },
    });

    // ECS agent endpoints: EC2 container instances in isolated subnets register through these.
    interfaceEndpoint('EcsEndpoint', ec2.InterfaceVpcEndpointAwsService.ECS);
    interfaceEndpoint('EcsAgentEndpoint', ec2.InterfaceVpcEndpointAwsService.ECS_AGENT);
    interfaceEndpoint('EcsTelemetryEndpoint', ec2.InterfaceVpcEndpointAwsService.ECS_TELEMETRY);

    const gpuTemplate = new ec2.LaunchTemplate(this, 'GpuLaunchTemplate', {
      requireImdsv2: true,
      httpPutResponseHopLimit: 1,
      blockDevices: [{ deviceName: '/dev/xvda', volume: ec2.BlockDeviceVolume.ebs(200, { encrypted: true, volumeType: ec2.EbsDeviceVolumeType.GP3 }) }],
    });
    // Root volumes use EBS encryption with the AWS managed key: Batch launches instances through
    // Auto Scaling, whose service-linked role would otherwise need grants on the project CMK.
    // Fixed logical ID: an EC2 CE updates maxvCpus in place (no replacement, running jobs keep going).
    const gpuEnv = new batch.ManagedEc2EcsComputeEnvironment(this, 'GpuEnv64', {
      ...network,
      // Several single-GPU types: Tokyo often lacks g6 capacity in a given AZ.
      instanceTypes: ['g6.xlarge', 'g6.2xlarge', 'g6e.xlarge', 'g5.xlarge', 'g5.2xlarge', 'g4dn.xlarge', 'g4dn.2xlarge'].map((t) => new ec2.InstanceType(t)),
      useOptimalInstanceClasses: false,
      images: [{ imageType: batch.EcsMachineImageType.ECS_AL2023_NVIDIA }],
      allocationStrategy: batch.AllocationStrategy.BEST_FIT_PROGRESSIVE,
      minvCpus: 0,
      maxvCpus: props.maxGpuVcpus,
      launchTemplate: gpuTemplate,
      updateToLatestImageVersion: true,
    });
    const gpuQueue = new batch.JobQueue(this, 'GpuQueue', { computeEnvironments: [{ computeEnvironment: gpuEnv, order: 1 }], priority: 10 });

    // Large-disk Graviton EC2 for AutoSim searches at TRAIN_SIZE 384: AutoSim keeps 3x its ~62 GiB eval
    // scratch free, more than Fargate's 200 GiB ephemeral maximum allows.
    const bigDiskTemplate = new ec2.LaunchTemplate(this, 'BigDiskLaunchTemplate', {
      requireImdsv2: true,
      httpPutResponseHopLimit: 1,
      blockDevices: [{ deviceName: '/dev/xvda', volume: ec2.BlockDeviceVolume.ebs(800, { encrypted: true, volumeType: ec2.EbsDeviceVolumeType.GP3 }) }],
    });
    const bigCpuEnv = new batch.ManagedEc2EcsComputeEnvironment(this, 'BigCpuEnv', {
      ...network,
      instanceTypes: ['r7g.8xlarge', 'r6g.8xlarge', 'r8g.8xlarge'].map((t) => new ec2.InstanceType(t)),
      useOptimalInstanceClasses: false,
      images: [{ imageType: batch.EcsMachineImageType.ECS_AL2023 }],
      allocationStrategy: batch.AllocationStrategy.BEST_FIT_PROGRESSIVE,
      minvCpus: 0,
      maxvCpus: 128,
      launchTemplate: bigDiskTemplate,
      updateToLatestImageVersion: true,
    });
    const bigCpuQueue = new batch.JobQueue(this, 'BigCpuQueue', { computeEnvironments: [{ computeEnvironment: bigCpuEnv, order: 1 }], priority: 10 });

    const role = (id: string, description: string) =>
      new iam.Role(this, id, { assumedBy: new iam.ServicePrincipal('ecs-tasks.amazonaws.com'), description });
    const trainOnly = ['exp/*/data/train_pool.npz', 'exp/*/data/val.npz', 'exp/*/data/condition_order.json'];
    const toolsRole = role('ExpToolsRole', 'Trusted experiment tools: assemble data, project inputs, baselines, scoring, report');
    dataBucket.grantRead(toolsRole, 'runs/*');
    dataBucket.grantReadWrite(toolsRole, 'exp/*');
    const nnRole = role('NnJobRole', 'NN training/inference: train/val data, test inputs only, own outputs');
    [...trainOnly, 'exp/*/inputs/*', 'exp/*/nn/*'].forEach((p) => dataBucket.grantRead(nnRole, p));
    dataBucket.grantPut(nnRole, 'exp/*/nn/*');
    dataBucket.grantPut(nnRole, 'exp/*/timings/nn-*.json');
    dataBucket.grantPut(nnRole, 'exp/*/pred/*');
    const searchRole = role('AutoSimSearchRole', 'AutoSim search: train/val data only, own outputs, experiment Bedrock profiles');
    trainOnly.forEach((p) => dataBucket.grantRead(searchRole, p));
    dataBucket.grantPut(searchRole, 'exp/*/autosim/*');
    [...bedrockStatements, ...experimentBedrock].forEach((statement) => searchRole.addToPolicy(statement));
    const programRole = role('AutoSimProgramRole', 'Runs a selected AutoSim program on test inputs; no Bedrock, no truth');
    ['exp/*/data/train_pool.npz', 'exp/*/data/condition_order.json', 'exp/*/inputs/*', 'exp/*/autosim/*'].forEach((p) => dataBucket.grantRead(programRole, p));
    dataBucket.grantPut(programRole, 'exp/*/pred/*');
    dataBucket.grantPut(programRole, 'exp/*/timings/autosim.json');

    const expEnv = { DATA_BUCKET: dataBucket.bucketName, AWS_REGION: region };
    const toolsJob = new batch.EcsJobDefinition(this, 'ExpToolsJobDef', {
      container: new batch.EcsFargateContainerDefinition(this, 'ExpToolsContainer', {
        ...common, image: ecs.ContainerImage.fromEcrRepository(toolsRepo, imageTag),
        cpu: 8, memory: Size.gibibytes(32), ephemeralStorageSize: Size.gibibytes(150), jobRole: toolsRole,
        environment: { ...expEnv, OMP_NUM_THREADS: '8' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'exp-tools' }),
      }),
      timeout: Duration.hours(8), retryAttempts: 2, propagateTags: true,
    });
    const nnJob = new batch.EcsJobDefinition(this, 'NnJobDef', {
      container: new batch.EcsEc2ContainerDefinition(this, 'NnContainer', {
        image: ecs.ContainerImage.fromEcrRepository(nnRepo, imageTag), executionRole, user: '1001',
        cpu: 4, memory: Size.gibibytes(14), gpu: 1, jobRole: nnRole, environment: expEnv,
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'nn' }),
      }),
      timeout: Duration.hours(6), retryAttempts: 2, propagateTags: true,
    });
    const searchJob = new batch.EcsJobDefinition(this, 'AutoSimSearchJobDef', {
      container: new batch.EcsFargateContainerDefinition(this, 'AutoSimSearchContainer', {
        ...common, image: ecs.ContainerImage.fromEcrRepository(runnerRepo, imageTag),
        // 200 GiB (Fargate maximum): at TRAIN_SIZE 384 AutoSim needs ~62 GiB of eval scratch and keeps twice that free.
        cpu: 8, memory: Size.gibibytes(32), ephemeralStorageSize: Size.gibibytes(200), jobRole: searchRole,
        environment: { ...expEnv, AUTOSIM_EVAL_CONCURRENCY: '6', AUTOSIM_AGENT_BUDGET_SECONDS: '2700' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'autosim-search' }),
      }),
      timeout: Duration.hours(16), retryAttempts: 1, propagateTags: true,
    });
    // Same search container on the large-disk EC2 queue (32 vCPU / 256 GiB hosts, 800 GiB root volume; 116 GiB ran out of memory in the scaffold eval).
    // Each candidate evaluation may run up to 6 h (AutoSim default 1 h) because 384 trajectories give ~6x the windows.
    const searchEc2Job = new batch.EcsJobDefinition(this, 'AutoSimSearchEc2JobDef', {
      container: new batch.EcsEc2ContainerDefinition(this, 'AutoSimSearchEc2Container', {
        image: ecs.ContainerImage.fromEcrRepository(runnerRepo, imageTag), executionRole, user: '1001',
        cpu: 30, memory: Size.gibibytes(240), jobRole: searchRole,
        environment: { ...expEnv, AUTOSIM_EVAL_CONCURRENCY: '6', AUTOSIM_EVAL_WALL_SECONDS: '21600', AUTOSIM_AGENT_BUDGET_SECONDS: '2700' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'autosim-search-ec2' }),
      }),
      timeout: Duration.days(14), retryAttempts: 1, propagateTags: true,
    });
    const programJob = new batch.EcsJobDefinition(this, 'AutoSimProgramJobDef', {
      container: new batch.EcsFargateContainerDefinition(this, 'AutoSimProgramContainer', {
        ...common, image: ecs.ContainerImage.fromEcrRepository(runnerRepo, imageTag),
        cpu: 8, memory: Size.gibibytes(32), ephemeralStorageSize: Size.gibibytes(100), jobRole: programRole,
        environment: { ...expEnv, JOB: 'predict', OMP_NUM_THREADS: '8' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'autosim-program' }),
      }),
      timeout: Duration.hours(4), retryAttempts: 1, propagateTags: true,
    });
    const xlbRole = role('XlbJobRole', 'XLB reference CFD: scenarios and validation restart benchmarks');
    dataBucket.grantRead(xlbRole, 'exp/*/inputs/val_inputs.npz');
    dataBucket.grantRead(xlbRole, 'exp/*/timing-state/val.npz');
    dataBucket.grantPut(xlbRole, 'exp/*/timing-state/val.npz');
    dataBucket.grantPut(xlbRole, 'exp/*/timings/xlb.json');
    dataBucket.grantPut(xlbRole, 'runs/*/scenarios/*');
    const xlbJob = new batch.EcsJobDefinition(this, 'XlbJobDef', {
      container: new batch.EcsEc2ContainerDefinition(this, 'XlbContainer', {
        image: ecs.ContainerImage.fromEcrRepository(xlbRepo, imageTag), executionRole, user: '1001',
        cpu: 4, memory: Size.gibibytes(14), gpu: 1, jobRole: xlbRole,
        environment: { ...expEnv, XLA_PYTHON_CLIENT_PREALLOCATE: 'false' },
        logging: ecs.LogDriver.awsLogs({ logGroup: jobLogs, streamPrefix: 'xlb' }),
      }),
      timeout: Duration.hours(12),
      retryAttempts: 3,
      retryStrategies: [
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
        batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.CANNOT_PULL_CONTAINER),
        batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom({ onExitCode: '*' })),
      ],
      propagateTags: true,
    });
    xlbJob.node.addDependency(nnImages);
    new cdk.CfnOutput(this, 'OutXlbJobDef', { value: xlbJob.jobDefinitionArn });
    [toolsJob, searchJob, searchEc2Job, programJob].forEach((job) => job.node.addDependency(images));
    new cdk.CfnOutput(this, 'OutAutoSimSearchEc2JobDef', { value: searchEc2Job.jobDefinitionArn });
    new cdk.CfnOutput(this, 'BigCpuQueueArn', { value: bigCpuQueue.jobQueueArn });
    nnJob.node.addDependency(nnImages);
    new cdk.CfnOutput(this, 'OutExpToolsJobDef', { value: toolsJob.jobDefinitionArn });
    new cdk.CfnOutput(this, 'OutNnJobDef', { value: nnJob.jobDefinitionArn });
    new cdk.CfnOutput(this, 'OutAutoSimSearchJobDef', { value: searchJob.jobDefinitionArn });
    new cdk.CfnOutput(this, 'OutAutoSimProgramJobDef', { value: programJob.jobDefinitionArn });
    new cdk.CfnOutput(this, 'GpuQueueArn', { value: gpuQueue.jobQueueArn });
    new cdk.CfnOutput(this, 'CpuQueueArn', { value: autosimQueue.jobQueueArn });
    new cdk.CfnOutput(this, 'SpotQueueArn', { value: solverQueue.jobQueueArn });

    // ---------------------------------------------------------------- Orchestration (Step Functions)
    const defaults = new sfn.Pass(this, 'Defaults', {
      parameters: { scenarios: 48, seed: 17, iterations: 4, effort: 'high' },
      resultPath: '$.defaults',
    });
    const merge = new sfn.Pass(this, 'MergeInput', {
      parameters: { 'config.$': 'States.JsonMerge($.defaults, $$.Execution.Input, false)' },
    });
    const sweep = new tasks.BatchSubmitJob(this, 'CfdSweep', {
      jobName: 'cfd-sweep',
      jobQueueArn: solverQueue.jobQueueArn,
      jobDefinitionArn: solverJob.jobDefinitionArn,
      arraySize: sfn.JsonPath.numberAt('$.config.scenarios'),
      containerOverrides: {
        environment: {
          RUN_ID: sfn.JsonPath.stringAt('$$.Execution.Name'),
          N_SCENARIOS: sfn.JsonPath.format('{}', sfn.JsonPath.stringAt('$.config.scenarios')),
          SEED: sfn.JsonPath.format('{}', sfn.JsonPath.stringAt('$.config.seed')),
        },
      },
      resultPath: sfn.JsonPath.DISCARD,
    });
    const search = new tasks.BatchSubmitJob(this, 'AutoSimSearch', {
      jobName: 'autosim-search',
      jobQueueArn: autosimQueue.jobQueueArn,
      jobDefinitionArn: runnerJob.jobDefinitionArn,
      containerOverrides: {
        environment: {
          RUN_ID: sfn.JsonPath.stringAt('$$.Execution.Name'),
          AUTOSIM_ITERATIONS: sfn.JsonPath.format('{}', sfn.JsonPath.stringAt('$.config.iterations')),
          AGENT_EFFORT: sfn.JsonPath.stringAt('$.config.effort'),
        },
      },
      resultPath: sfn.JsonPath.DISCARD,
    });
    const failed = new sfn.Fail(this, 'PipelineFailed', { cause: 'A Batch job failed; see the job log in CloudWatch' });
    const invalid = new sfn.Fail(this, 'InvalidInput', { cause: 'scenarios 5..512, seed >= 0, iterations 0..50 (numbers); effort low|medium|high|xhigh' });
    const done = new sfn.Pass(this, 'Results', {
      parameters: {
        'runId.$': '$$.Execution.Name',
        'results.$': `States.Format('s3://${dataBucket.bucketName}/runs/{}/autosim/', $$.Execution.Name)`,
      },
    });
    sweep.addCatch(failed);
    search.addCatch(failed);
    const validate = new sfn.Choice(this, 'ValidateInput')
      .when(sfn.Condition.and(
        sfn.Condition.isNumeric('$.config.scenarios'),
        sfn.Condition.numberGreaterThanEquals('$.config.scenarios', 5),
        sfn.Condition.numberLessThanEquals('$.config.scenarios', 512),
        sfn.Condition.isNumeric('$.config.seed'),
        sfn.Condition.numberGreaterThanEquals('$.config.seed', 0),
        sfn.Condition.isNumeric('$.config.iterations'),
        sfn.Condition.numberGreaterThanEquals('$.config.iterations', 0),
        sfn.Condition.numberLessThanEquals('$.config.iterations', 50),
        sfn.Condition.isString('$.config.effort'),
        sfn.Condition.or(...['low', 'medium', 'high', 'xhigh'].map((e) => sfn.Condition.stringEquals('$.config.effort', e))),
      ), sweep.next(search).next(done))
      .otherwise(invalid);
    const pipeline = new sfn.StateMachine(this, 'Pipeline', {
      stateMachineName: `${name}-pipeline`,
      definitionBody: sfn.DefinitionBody.fromChainable(defaults.next(merge).next(validate)),
      timeout: Duration.hours(16),
      tracingEnabled: true,
      logs: { destination: logGroup('PipelineLogs', `/aws/vendedlogs/states/${name}-pipeline`), level: sfn.LogLevel.ALL, includeExecutionData: true },
      encryptionConfiguration: new sfn.CustomerManagedEncryptionConfiguration(key),
    });

    // Step Functions validates the CMK with the execution role at create time, before the
    // state machine ARN exists, so the encryption-context-scoped CDK grant alone is not enough.
    key.grant(pipeline.role, 'kms:Decrypt', 'kms:GenerateDataKey');
    // With a customer managed key, Step Functions uses the "...Redacted" managed rule for Batch .sync.
    pipeline.addToRolePolicy(new iam.PolicyStatement({
      actions: ['events:PutTargets', 'events:PutRule', 'events:DescribeRule'],
      resources: [`arn:aws:events:${region}:${account}:rule/StepFunctionsGetEventsForBatchJobsRuleRedacted`],
    }));
    // .sync polls and, on stop/timeout, terminates the jobs it submitted.
    pipeline.addToRolePolicy(new iam.PolicyStatement({ actions: ['batch:DescribeJobs'], resources: ['*'] }));
    pipeline.addToRolePolicy(new iam.PolicyStatement({ actions: ['batch:TerminateJob'], resources: [`arn:aws:batch:${region}:${account}:job/*`] }));

    // ---------------------------------------------------------------- Outputs
    new cdk.CfnOutput(this, 'StateMachineArn', { value: pipeline.stateMachineArn });
    new cdk.CfnOutput(this, 'DataBucketName', { value: dataBucket.bucketName });
    new cdk.CfnOutput(this, 'BedrockInferenceProfile', { value: profileArn });
    new cdk.CfnOutput(this, 'ImageTag', { value: imageTag });
    new cdk.CfnOutput(this, 'BatchLogGroup', { value: jobLogs.logGroupName });

    // ---------------------------------------------------------------- cdk-nag: accepted findings, scoped to the construct, with the reason
    const ack = (scope: Construct, ids: string[], reason: string) =>
      ids.forEach((rule) => cdk.Validations.of(scope).acknowledge({ id: `AwsSolutions-${rule}`, reason }));
    const kmsGrant = 'KMS data-key actions (GenerateDataKey*, ReEncrypt*) come from CDK grants and are limited to the project CMK.';
    ack(solverRole, ['IAM5'], `${kmsGrant} S3 writes are limited to runs/*/scenarios/*; the run ID is chosen at execution time.`);
    ack(runnerRole, ['IAM5'], `${kmsGrant} S3 is limited to runs/* (read) and runs/*/dataset|autosim/* (write). Bedrock foundation-model ARNs use a region wildcard because the cross-Region inference profile routes to any Region; the bedrock:InferenceProfileArn condition pins them to one profile.`);
    ack(executionRole, ['IAM5'], 'ecr:GetAuthorizationToken has no resource-level scope.');
    ack(imageBuild, ['IAM5'], `${kmsGrant} CodeBuild report groups, its log group and the CDK asset bucket are CDK-generated scopes; ecr:GetAuthorizationToken has no resource scope.`);
    ack(pipeline, ['IAM5'], 'Step Functions .sync for Batch needs batch:DescribeJobs/TerminateJob (no resource scope) and the EventBridge managed rule; job definitions are referenced by revision.');
    ack(s3PrefixList, ['IAM5'], 'ec2:DescribePrefixLists has no resource-level scope.');
    for (const fn of [onEvent, isComplete]) ack(fn, ['IAM4', 'L1'], 'AWSLambdaBasicExecutionRole only writes the function log group; Python 3.14 is the newest GA runtime in this CDK version.');
    ack(provider, ['IAM4', 'IAM5', 'L1', 'SF1', 'SF2'], 'CDK provider framework (custom-resource waiter): CDK chooses its runtime and policies; it only invokes the two image-build functions.');
    const prefixScoped = 'S3 access is limited to experiment prefixes (exp/*/data/train_pool|val|condition_order, inputs, own outputs); the experiment ID is chosen at run time.';
    ack(searchRole, ['IAM5'], `${kmsGrant} ${prefixScoped} Bedrock model ARNs use the same profile-pinned pattern as the main search role.`);
    ack(programRole, ['IAM5'], `${kmsGrant} ${prefixScoped}`);
    ack(nnRole, ['IAM5'], `${kmsGrant} ${prefixScoped}`);
    ack(toolsRole, ['IAM5'], `${kmsGrant} Trusted tools read runs/* and read/write exp/* (they assemble truth splits and score predictions).`);
    ack(nnBuild, ['IAM5'], `${kmsGrant} CodeBuild report groups, its log group and the CDK asset bucket are CDK-generated scopes; ecr:GetAuthorizationToken has no resource scope.`);
    ack(xlbRole, ['IAM5'], 'KMS data-key actions come from CDK grants on the project CMK; S3 writes limited to runs/*/scenarios/*.');
    ack(gpuEnv, ['IAM4'], 'AmazonEC2ContainerServiceforEC2Role is the AWS-managed policy the ECS agent on Batch container instances requires.');
    ack(bigCpuEnv, ['IAM4'], 'AmazonEC2ContainerServiceforEC2Role is the AWS-managed policy the ECS agent on Batch container instances requires.');
    const sdkFunction = this.node.tryFindChild('AWS679f53fac002430cb0da5b7982bd2287');
    if (sdkFunction) ack(sdkFunction, ['IAM4', 'L1'], 'CDK AwsCustomResource singleton used once at deploy time for ec2:DescribePrefixLists.');
  }
}
