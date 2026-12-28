import urllib.request,urllib.error,zipfile,statistics,math
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
ap=client('apigatewayv2')
lam=client('lambda')
if cmd=='api':
    pack=P('.pack')
    pack.mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','--platform','manylinux2014_x86_64','--python-version','3.12','--only-binary=:all:','-t',str(pack),'tokenizers==0.21.4'],check=True)
    s3.download_file(n,'weights/tokenizer.json',str(pack/'tokenizer.json'))
    with zipfile.ZipFile('function.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write('code/handler.py','handler.py')
        for f in pack.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(pack))
    r=role('api','lambda',[allow('sagemaker:InvokeEndpoint',root),allow(['logs:CreateLogStream','logs:PutLogEvents','logs:CreateLogGroup'],f'arn:aws:logs:us-east-1:{acct}:log-group:/aws/lambda/{n}:*')])
    time.sleep(15)
    fun=lam.create_function(FunctionName=n,Runtime='python3.12',Role=r,Handler='handler.handler',Code=dict(ZipFile=P('function.zip').read_bytes()),MemorySize=1024,Timeout=28,Environment=dict(Variables=dict(ENDPOINT=n)))['FunctionArn']
    a=ap.create_api(Name=n,ProtocolType='HTTP')
    aid=data['api']=a['ApiId']
    data['url']=a['ApiEndpoint']+'/summary'
    save()
    integ=ap.create_integration(ApiId=aid,IntegrationType='AWS_PROXY',IntegrationUri=fun,PayloadFormatVersion='2.0')
    ap.create_route(ApiId=aid,RouteKey='POST /summary',AuthorizationType='AWS_IAM',Target='integrations/'+integ['IntegrationId'])
    lam.add_permission(FunctionName=n,StatementId='route',Action='lambda:InvokeFunction',Principal='apigateway.amazonaws.com',SourceArn=f'arn:aws:execute-api:us-east-1:{acct}:{aid}/*/POST/summary')
    ap.create_stage(ApiId=aid,StageName='$default',AutoDeploy=True)
    print('POST /summary | AWS_IAM | Lambda 1024 MB | Qwen tokenizer | 2048 tokens')
elif cmd=='clean':
    if 'api' in data:absent(ap.delete_api,ApiId=data['api'])
    absent(lam.delete_function,FunctionName=n)
elif cmd=='metrics':
    cw=client('cloudwatch')
    now=datetime.datetime.now(datetime.timezone.utc)
    for metric in ['GPUUtilization','GPUMemoryUtilization','CPUUtilization','MemoryUtilization']:
        pts=cw.get_metric_statistics(Namespace='/aws/sagemaker/Endpoints',MetricName=metric,Dimensions=[dict(Name='EndpointName',Value=n),dict(Name='VariantName',Value='AllTraffic')],StartTime=now-datetime.timedelta(minutes=60),EndTime=now,Period=60,Statistics=['Average','Maximum'])['Datapoints']
        rows=[(p['Timestamp'].isoformat(),round(p['Average'],2),round(p['Maximum'],2)) for p in sorted(pts,key=lambda x:x['Timestamp'])]
        print(metric,rows[-3:])
        data.setdefault('metrics',{})[metric]=rows
    P('run-metrics.json').write_text(json.dumps(data['metrics']))
else:
    creds=boto3.Session().get_credentials().get_frozen_credentials()
    def ask(ticket):
        raw=json.dumps(dict(ticket=ticket)).encode()
        req=AWSRequest(method='POST',url=data['url'],data=raw,headers={'Content-Type':'application/json'})
        SigV4Auth(creds,'execute-api','us-east-1').add_auth(req)
        start=time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(data['url'],raw,dict(req.headers)),timeout=35) as f:
                res=dict(status=f.status,**json.load(f))
        except urllib.error.HTTPError as e:res=dict(status=e.code,detail=e.read().decode()[:160])
        res.update(ms=round((time.perf_counter()-start)*1000),ticket=ticket)
        return res
    if cmd=='ask':print(ask(' '.join(sys.argv[2:])))
    else:
        ep=status()
        assert ep['EndpointStatus']=='InService'
        size=ep['EndpointConfigName'].split('-')[-1]
        result=dict(size=size,endpoint=n,region='us-east-1',instance='ml.g6.xlarge',scenarios=[])
        short='My replacement keyboard arrived with a broken space bar. Please arrange an exchange.'
        long=' '.join('Day %d: The team checked the tracking page. No delivery scan appeared.'%i for i in range(65))+' My replacement keyboard is still missing. Please investigate.'
        print('Warm-up',ask(short),flush=True)
        for title,c,items in [('Baseline',1,[short]*10),('Concurrent',5,[short]*10),('Burst',10,[short]*10),('Long',1,[long]*10),('Mixed',10,[short,long]*5),('Oversized',1,[long*3])]:
            now=time.time()
            with ThreadPoolExecutor(c) as pool: rows=list(pool.map(ask,items))
            elapsed=time.time()-now
            for row in rows:row.pop('ticket')
            ok=[r for r in rows if r['status']==200]
            lat=sorted(r['ms'] for r in ok)
            s=dict(name=title,clients=c,start=int(now),seconds=round(elapsed,3),ok=len(ok),mean=round(statistics.mean(lat)) if lat else None,p95=lat[math.ceil(.95*len(lat))-1] if lat else None,tps=round(sum(r['output'] for r in ok)/elapsed,2),rows=rows)
            print(title,c,len(ok),'mean',s['mean'],'p95',s['p95'],'tok/s',s['tps'],rows[0]['status'],flush=True)
            result['scenarios'].append(s)
            P('run-'+size+'.json').write_text(json.dumps(result))
