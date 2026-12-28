"""Offline boundary checks. These fixtures never enter the report."""
import io,json,os,sys,unittest,types,runpy
from unittest.mock import patch,Mock
class Boundary(unittest.TestCase):
    def setUp(self):
        self.rt=Mock()
        self.rt.invoke_endpoint.return_value={'Body':io.BytesIO(b'[{"generated_text":"exchange"}]')}
        tok=Mock()
        tok.encode.side_effect=lambda x:types.SimpleNamespace(ids=list(x))
        modules={'boto3':types.SimpleNamespace(client=lambda _:self.rt),'tokenizers':types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _:tok))}
        with patch.dict(sys.modules,modules):
            self.handler=runpy.run_path('code/handler.py')['handler']
    def send(self,x):
        with patch.dict(os.environ,ENDPOINT='test'):
            return self.handler({'body':json.dumps({'ticket':x})},None)['statusCode']
    def test_empty(self):
        self.assertEqual(self.send('  '),400)
        self.rt.invoke_endpoint.assert_not_called()
    def test_too_long(self):
        self.assertEqual(self.send('x'*2048),413)
        self.rt.invoke_endpoint.assert_not_called()
    def test_ok(self):
        self.assertEqual(self.send('broken keyboard'),200)
        self.rt.invoke_endpoint.assert_called_once()
    def test_wrong_type(self):
        self.assertEqual(self.send(42),400)
        self.rt.invoke_endpoint.assert_not_called()
if __name__=='__main__':unittest.main()
