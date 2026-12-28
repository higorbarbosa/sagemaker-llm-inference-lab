"""Export a small allowlist of deployment properties. No account IDs or credentials."""
import json,sys,boto3,pathlib
P=pathlib.Path
d=json.loads(P('.session').read_text())
n=d['name']
boto3.setup_default_session(region_name='us-east-1')
c=boto3.client
sm=c('sagemaker')
ep=sm.describe_endpoint(EndpointName=n)
config=ep['EndpointConfigName']
v=sm.describe_endpoint_config(EndpointConfigName=config)['ProductionVariants'][0]
api=c('apigatewayv2').get_routes(ApiId=d['api'])['Items'][0]
f=c('lambda').get_function_configuration(FunctionName=n)
m=sm.describe_model(ModelName=v['ModelName'])['PrimaryContainer']
def pick(x,keys):return {k:str(x[k]) for k in keys.split() if k in x}
r={'Amazon S3':{o['Key']:str(o['Size'])+' B' for o in c('s3').list_objects_v2(Bucket=n)['Contents']},
   'Amazon SageMaker AI':dict(**pick(ep,'EndpointName EndpointStatus EndpointConfigName CreationTime LastModifiedTime'),**pick(v,'InstanceType InitialInstanceCount ContainerStartupHealthCheckTimeoutInSeconds')),
   'LMI container':dict(Image=m['Image'].split('/')[-1],**m['Environment']),
   'Amazon API Gateway':pick(api,'RouteKey AuthorizationType'),
   'AWS Lambda':pick(f,'FunctionName Runtime MemorySize Timeout State Handler'),
   'EventBridge Scheduler':pick(c('scheduler').get_schedule(Name=n),'State ScheduleExpression ActionAfterCompletion')}
for k,items in r.items(): print(k,*items.values(),sep='  ')
P('run-inspect'+config.split('-')[-1]+'.json').write_text(json.dumps(r,indent=2))
