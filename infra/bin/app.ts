#!/usr/bin/env node
import * as cdk from 'aws-cdk-lib';
import { AwsSolutionsChecks } from 'cdk-nag';
import { AutoSimAeroStack } from '../lib/autosim-aero-stack';

const app = new cdk.App();
const projectName: string = app.node.tryGetContext('projectName') ?? 'autosim-aero';

const stack = new AutoSimAeroStack(app, 'AutoSimAeroStack', {
  env: {
    account: process.env.CDK_DEFAULT_ACCOUNT,
    region: process.env.CDK_DEFAULT_REGION ?? 'ap-northeast-1',
  },
  description: 'Vehicle aerodynamics CFD sweep on AWS Batch + AutoSim surrogate search with Claude on Amazon Bedrock',
  projectName,
  bedrockInferenceProfileId: app.node.tryGetContext('bedrockInferenceProfileId') ?? 'global.anthropic.claude-opus-5-5',
  maxSolverVcpus: Number(app.node.tryGetContext('maxSolverVcpus') ?? 64),
  retainData: String(app.node.tryGetContext('retainData') ?? 'true') !== 'false',
  experimentProfileIds: app.node.tryGetContext('experimentProfileIds') ?? [],
  maxGpuVcpus: Number(app.node.tryGetContext('maxGpuVcpus') ?? 64),
});

cdk.Tags.of(stack).add('Project', projectName);
cdk.Tags.of(stack).add('DataClassification', 'Confidential');
cdk.Validations.of(app).addPlugins(new AwsSolutionsChecks(app, { verbose: true }));
