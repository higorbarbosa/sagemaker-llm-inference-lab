"""SupportLens. Run from this directory in us-east-1 CloudShell."""
import boto3,json,sys,uuid,time,datetime,subprocess,pathlib,os
from concurrent.futures import ThreadPoolExecutor
P=pathlib.Path
boto3.setup_default_session(region_name='us-east-1')
client=boto3.client
s3,sm,iam,sch,logs=[client(k) for k in ['s3','sagemaker','iam','scheduler','logs']]
state=P('.session')
def save():
    state.write_text(json.dumps(data))
data=json.loads(state.read_text()) if state.exists() else {}
n=data.get('name')
cmd=sys.argv[1]
if cmd=='prepare':
    if n: sys.exit('Session exists. Run clean first.')
    n='supportlens-'+uuid.uuid4().hex[:10]
    s3.create_bucket(Bucket=n)
    data={'name':n}
    save()
    print('Private bucket',n,flush=True)
    rev='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
    for f in 'config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors'.split():
        url=f'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/{rev}/{f}'
        with subprocess.Popen(['curl','-fsSL',url],stdout=subprocess.PIPE) as p:
            s3.upload_fileobj(p.stdout,n,'weights/'+f)
            if p.wait():sys.exit('Download failed. Run clean.')
        print(f,s3.head_object(Bucket=n,Key='weights/'+f)['ContentLength'],'bytes',flush=True)
    data['ready']=True
    save()
    sys.exit()
if not n:sys.exit('Run prepare first.')
acct=client('sts').get_caller_identity()['Account']
root=f'arn:aws:sagemaker:us-east-1:{acct}:endpoint/{n}'
group='/aws/sagemaker/Endpoints/'+n
def allow(actions,res):
    return dict(Effect='Allow',Action=actions,Resource=res)
def role(key,service,policies):
    name=n+'-'+key
    trust=dict(Version='2012-10-17',Statement=[dict(Effect='Allow',Principal={'Service':service+'.amazonaws.com'},Action='sts:AssumeRole')])
    arn=iam.create_role(RoleName=name,AssumeRolePolicyDocument=json.dumps(trust))['Role']['Arn']
    iam.put_role_policy(RoleName=name,PolicyName='lab',PolicyDocument=json.dumps(dict(Version='2012-10-17',Statement=policies)))
    return arn
def absent(fn,**kw):
    try:fn(**kw)
    except Exception as e:
        if getattr(e,'response',{}).get('Error',{}).get('Code') not in ['ResourceNotFoundException','NoSuchEntity','NotFoundException','ResourceNotFound']:raise
def status():
    try:return sm.describe_endpoint(EndpointName=n)
    except sm.exceptions.ClientError as e:
        if 'Could not find' in str(e) or 'does not exist' in str(e):return {}
        raise
def deploy(size):
    name=n+'-'+str(size)
    env=dict(HF_MODEL_ID='/opt/ml/model',OPTION_TENSOR_PARALLEL_DEGREE='1',OPTION_GPU_MEMORY_UTILIZATION='0.80',OPTION_MAX_MODEL_LEN='2048',OPTION_MAX_ROLLING_BATCH_SIZE=str(size),OPTION_ROLLING_BATCH='vllm',OPTION_DTYPE='fp16',OPTION_ENFORCE_EAGER='true')
    image='763104351884.dkr.ecr.us-east-1.amazonaws.com/djl-inference:0.36.0-lmi20.0.0-cu128-v1.0'
    print(image.split(':')[-1],env,flush=True)
    src=dict(S3Uri=f's3://{n}/weights/',S3DataType='S3Prefix',CompressionType='None')
    sm.create_model(ModelName=name,ExecutionRoleArn=data['role'],PrimaryContainer=dict(Image=image,Environment=env,ModelDataSource=dict(S3DataSource=src)))
    sm.create_endpoint_config(EndpointConfigName=name,ProductionVariants=[dict(VariantName='AllTraffic',ModelName=name,InstanceType='ml.g5.xlarge',InitialInstanceCount=1,InitialVariantWeight=1,ContainerStartupHealthCheckTimeoutInSeconds=900)])
    sm.create_endpoint(EndpointName=n,EndpointConfigName=name)
    print(n,name,'Creating')
def remove():
    ep=status()
    if ep and ep['EndpointStatus']=='Creating':
        print('Waiting for SageMaker to allow deletion. Keep this terminal open.',flush=True)
        while ep.get('EndpointStatus')=='Creating':
            time.sleep(20)
            ep=status()
    if ep and ep['EndpointStatus']!='Deleting':sm.delete_endpoint(EndpointName=n)
    for _ in range(100):
        if not status():return
        time.sleep(10)
    sys.exit('Check endpoint in console and repeat clean')
if cmd=='start' and data.get('ready') and 'role' not in data:
    logs.create_log_group(logGroupName=group)
    data['role']=role('model','sagemaker',[allow('s3:GetObject',f'arn:aws:s3:::{n}/weights/*'),allow(['s3:ListBucket','s3:GetBucketLocation'],f'arn:aws:s3:::{n}'),allow(['ecr:GetAuthorizationToken','cloudwatch:PutMetricData'],'*'),allow(['ecr:BatchGetImage','ecr:GetDownloadUrlForLayer','ecr:BatchCheckLayerAvailability'],'arn:aws:ecr:us-east-1:763104351884:repository/djl-inference'),allow(['logs:CreateLogStream','logs:PutLogEvents','logs:CreateLogGroup','logs:DescribeLogStreams'],f'arn:aws:logs:us-east-1:{acct}:log-group:{group}:*')])
    save()
    guard=role('timer','scheduler',[allow('sagemaker:DeleteEndpoint',root)])
    data['until']=int(time.time())+3600
    save()
    when=datetime.datetime.fromtimestamp(data['until'],datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    time.sleep(16)
    sch.create_schedule(Name=n,ScheduleExpression=f'at({when})',FlexibleTimeWindow={'Mode':'OFF'},ActionAfterCompletion='DELETE',Target=dict(Arn='arn:aws:scheduler:::aws-sdk:sagemaker:deleteEndpoint',RoleArn=guard,Input=json.dumps({'EndpointName':n}),RetryPolicy=dict(MaximumRetryAttempts=5,MaximumEventAgeInSeconds=900)))
    print('Endpoint deletion scheduled',when,'UTC',flush=True)
    deploy(1)
elif cmd=='tune':
    if time.time()>data['until']-1500:sys.exit('Insufficient time. Run clean.')
    remove()
    if time.time()<data['until']-1200:deploy(16)
elif cmd=='status':
    ep=status()
    print(n,ep.get('EndpointStatus','Absent'),ep.get('EndpointConfigName',''),ep.get('FailureReason',''))
    print('Minutes to deletion:',round((data.get('until',0)-time.time())/60,1))
elif cmd=='clean':
    remove()
    print('Endpoint absent',n)
    import runpy
    if P('code/api.py').exists():runpy.run_path('code/api.py',init_globals=globals())
    for size in ['1','16']:
        name=n+'-'+size
        if sm.list_endpoint_configs(NameContains=name)['EndpointConfigs']:sm.delete_endpoint_config(EndpointConfigName=name)
        if sm.list_models(NameContains=name)['Models']:sm.delete_model(ModelName=name)
    absent(sch.delete_schedule,Name=n)
    for k in ['model','timer','api']:
        absent(iam.delete_role_policy,RoleName=n+'-'+k,PolicyName='lab')
        absent(iam.delete_role,RoleName=n+'-'+k)
    for g in [group,'/aws/lambda/'+n]:absent(logs.delete_log_group,logGroupName=g)
    bucket=boto3.resource('s3').Bucket(n)
    bucket.objects.all().delete()
    bucket.delete()
    print('Removed model artifacts, bucket, configs, models, schedule, roles and log groups.')
    state.unlink()
elif cmd in ('api','run','metrics','ask'):
    exec(P('code/api.py').read_text())
else:sys.exit('Check command and session.')
