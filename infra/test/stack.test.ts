import * as cdk from 'aws-cdk-lib';
import { Match, Template } from 'aws-cdk-lib/assertions';
import { AutoSimAeroStack } from '../lib/autosim-aero-stack';

// Same feature flags as cdk.json, so the test synthesizes what cdk deploy synthesizes.
const app = new cdk.App({ context: require('../cdk.json').context });
const stack = new AutoSimAeroStack(app, 'Test', {
  env: { account: '111111111111', region: 'ap-northeast-1' },
  projectName: 'test',
  bedrockInferenceProfileId: 'global.anthropic.claude-opus-5-5',
  maxSolverVcpus: 64,
  retainData: true,
});
const template = Template.fromStack(stack);

test('network has no Internet path', () => {
  template.resourceCountIs('AWS::EC2::NatGateway', 0);
  template.resourceCountIs('AWS::EC2::InternetGateway', 0);
  template.hasResourceProperties('AWS::EC2::FlowLog', { TrafficType: 'ALL' });
});

test('Batch jobs run on arm64 Fargate without public IPs', () => {
  template.resourcePropertiesCountIs('AWS::Batch::JobDefinition', {
    ContainerProperties: Match.objectLike({
      RuntimePlatform: { CpuArchitecture: 'ARM64', OperatingSystemFamily: 'LINUX' },
      NetworkConfiguration: { AssignPublicIp: 'DISABLED' },
    }),
  }, 2);
  template.hasResourceProperties('AWS::Batch::ComputeEnvironment', {
    ComputeResources: Match.objectLike({ Type: 'FARGATE_SPOT' }),
  });
});

test('data bucket is KMS-encrypted, versioned, private and TLS-only', () => {
  template.hasResourceProperties('AWS::S3::Bucket', {
    BucketEncryption: { ServerSideEncryptionConfiguration: [Match.objectLike({ ServerSideEncryptionByDefault: { SSEAlgorithm: 'aws:kms', KMSMasterKeyID: Match.anyValue() } })] },
    VersioningConfiguration: { Status: 'Enabled' },
    PublicAccessBlockConfiguration: { BlockPublicAcls: true, BlockPublicPolicy: true, IgnorePublicAcls: true, RestrictPublicBuckets: true },
  });
  template.hasResourceProperties('AWS::KMS::Key', { EnableKeyRotation: true });
});

test('Bedrock access is pinned to one inference profile', () => {
  const profile = 'arn:aws:bedrock:ap-northeast-1:111111111111:inference-profile/global.anthropic.claude-opus-5-5';
  template.hasResourceProperties('AWS::IAM::Policy', {
    PolicyDocument: {
      Statement: Match.arrayWith([
        Match.objectLike({ Sid: 'InvokeInferenceProfile', Resource: profile }),
        Match.objectLike({
          Sid: 'InvokeRoutedGlobalModel',
          Resource: 'arn:aws:bedrock:::foundation-model/anthropic.claude-opus-5-5',
          Condition: { StringEquals: { 'bedrock:InferenceProfileArn': profile, 'aws:RequestedRegion': 'unspecified' } },
        }),
      ]),
    },
  });
});

test('workload security group has no open egress', () => {
  const groups = template.findResources('AWS::EC2::SecurityGroup');
  for (const group of Object.values(groups)) {
    for (const rule of group.Properties.SecurityGroupEgress ?? []) {
      expect(rule.CidrIp).not.toBe('0.0.0.0/0');
    }
  }
  template.hasResourceProperties('AWS::EC2::SecurityGroupEgress', { IpProtocol: 'tcp', FromPort: 443, ToPort: 443 });
});

test('ECR repositories scan on push with immutable tags', () => {
  template.resourcePropertiesCountIs('AWS::ECR::Repository', {
    ImageScanningConfiguration: { ScanOnPush: true },
    ImageTagMutability: 'IMMUTABLE',
  }, 2);
});
