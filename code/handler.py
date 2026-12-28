import boto3,json,os,time
from tokenizers import Tokenizer
tok=Tokenizer.from_file('tokenizer.json')
rt=boto3.client('sagemaker-runtime')
def handler(event,ctx):
    def reply(status,**obj):
        return dict(statusCode=status,body=json.dumps(obj),headers={'Content-Type':'application/json'})
    try:
        payload=json.loads(event.get('body') or '{}')
    except (ValueError,TypeError):
        return reply(400,error='invalid JSON')
    if not isinstance(payload,dict) or not isinstance(payload.get('ticket'),str):
        return reply(400,error='ticket must be a string')
    text=payload['ticket'].strip()
    if not text:return reply(400,error='empty ticket')
    prompt=('<|im_start|>system\nSummarize the customer issue and next action in one sentence. Never invent facts.<|im_end|>\n'
            '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n')
    count=len(tok.encode(prompt).ids)
    if count+64>2048:return reply(413,error='context limit',tokens=count)
    start=time.perf_counter()
    payload=dict(inputs=prompt,parameters=dict(max_new_tokens=64,do_sample=False,return_full_text=False))
    res=rt.invoke_endpoint(EndpointName=os.environ['ENDPOINT'],ContentType='application/json',Accept='application/json',Body=json.dumps(payload))
    raw=json.load(res['Body'])
    ms=round((time.perf_counter()-start)*1000)
    if isinstance(raw,list):raw=raw[0]
    answer=raw['generated_text'].split('<|im_end|>')[0].strip()
    return reply(200,summary=answer,tokens=count,output=len(tok.encode(answer).ids),model_ms=ms)
