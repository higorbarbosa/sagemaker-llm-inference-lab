# SupportLens · runbook / execução

[English](../README.md) · [Português](../README.pt-BR.md)

From the repository root in us-east-1 CloudShell / Na raiz do repositório no CloudShell em us-east-1

```bash
python3 lab.py prepare
python3 lab.py start
python3 lab.py api
python3 lab.py status
# Wait for InService / Aguarde InService
python3 code/evidence.py
python3 lab.py run
python3 lab.py tune
python3 lab.py status
# Wait for InService / Aguarde InService
python3 code/evidence.py
python3 lab.py run
python3 lab.py metrics
python3 replay.py
python3 lab.py clean
```

CloudShell includes boto3 and curl. The API command bundles a Linux x86_64 tokenizer for Python 3.12. Local live option on an authenticated Linux workstation with these same dependencies and AWS permissions: run the entire exercise there, then before cleanup use `python3 replay.py --live` and open http://127.0.0.1:8742. Stop with Ctrl+C. Use fictional tickets only. The offline report needs Python 3 only.

O CloudShell inclui boto3 e curl. O comando api empacota o tokenizer Linux x86_64 para Python 3.12. Opção local ao vivo em Linux com as mesmas dependências e permissões AWS: execute todo o lab nessa máquina e, antes da limpeza, use `python3 replay.py --live` e abra http://127.0.0.1:8742. Encerre com Ctrl+C. Use apenas chamados fictícios. O relatório offline exige apenas Python 3.
