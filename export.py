from pathlib import Path
import json
files=['1','16','metrics','inspect1','inspect16']
data={key:json.loads(Path('run-'+key+'.json').read_text()) for key in files}
out=Path('supportlens-results.json')
out.write_text(json.dumps(data,indent=2))
print(out.resolve())
