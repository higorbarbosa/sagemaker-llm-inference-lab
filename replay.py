"""Build a local, offline report. Use --live to enable the loopback playground."""
import json,sys,pathlib,subprocess
from http.server import HTTPServer,BaseHTTPRequestHandler
P=pathlib.Path
live='--live' in sys.argv
prefix='run-' if P('run-1.json').exists() else 'sample/'
payload=[json.loads(P(prefix+k+'.json').read_text()) for k in ['1','16','metrics','inspect1','inspect16']]
def build(active):
    return P('viewer.html').read_text().replace('/*DATA*/',json.dumps(payload).replace('<','\\u003c')).replace('/*LIVE*/',str(active).lower())
P('report.html').write_text(build(False))
print('report.html ready',flush=True)
if live:
    if not P('.session').exists():sys.exit('Run on the host with the active lab session.')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(build(True).encode())
        def do_POST(self):
            if self.headers.get('Origin')!='http://127.0.0.1:8742' or self.path!='/ask' or int(self.headers.get('Content-Length',0))>12000:
                return self.send_error(403)
            import ast
            msg=self.rfile.read(int(self.headers['Content-Length'])).decode()
            result=ast.literal_eval(subprocess.check_output([sys.executable,'lab.py','ask',msg],text=True))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
    HTTPServer(('127.0.0.1',8742),Handler).serve_forever()
