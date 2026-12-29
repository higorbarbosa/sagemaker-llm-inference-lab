# Hands-on | Implantação e otimização de LLMs no Amazon SageMaker AI com LMI e vLLM

[English](README.md) · **SupportLens** · AIP-C01 · Skill 2.2.2

Quando você hospeda um modelo de linguagem, receber a primeira resposta já é um bom sinal. Mas e quando dez pessoas precisam de uma resposta ao mesmo tempo? Mesmo que os pesos caibam com folga na GPU, as requisições ainda disputam memória e processamento.

## Conhecendo o SupportLens

O SupportLens é uma aplicação de apoio à troca de turno no atendimento. Ele resume o histórico de um chamado em uma frase para que o próximo atendente saiba de onde continuar.

Um cliente acabou de receber um teclado com a barra de espaço quebrada. Outro já espera há 65 dias pela troca. Os resumos podem ter o mesmo tamanho, mas quanto texto o modelo precisa ler em cada caso?

Vamos manter o modelo e a instância de GPU e mudar o limite do lote de 1 para 16. Compare a espera de um atendente trabalhando sozinho com a de uma equipe que pede vários resumos ao mesmo tempo.

[Requisições gravadas](sample/16.json) · [Relatório HTML](report.html) (baixe e abra localmente) · [Guia do código](code/README.md)

#### Conhecendo a estrutura do projeto

📂 **sagemaker-llm-inference-lab/**<br>
├─ 📄 [`lab.py`](lab.py) — gerencia o endpoint<br>
├─ 📄 [`code/handler.py`](code/handler.py) — processa as chamadas<br>
└─ 📄 [`replay.py`](replay.py) — gera o relatório local

☁️ **O que vamos criar na AWS?**

O comando `lab.py prepare` coloca os arquivos do modelo no S3. A etapa start inicia um endpoint pago com GPU no SageMaker. A etapa api adiciona API Gateway e Lambda para inferência.

**Duas formas de acompanhar.** Reserve de 35 a 60 minutos na AWS, dependendo do provisionamento. Para explorar a execução gravada em dez minutos sem gastar, clone o repositório do passo 1 no computador, execute `python3 replay.py` e abra `report.html`. Use as abas indicadas nas legendas para acompanhar.

## Inferência autenticada com API Gateway, Lambda e SageMaker AI

![Acompanhe o chamado do CloudShell até a GPU A10G.](architecture/flow-pt.png)

*Acompanhe o chamado do CloudShell até a GPU A10G.* · [SVG editável](architecture/flow-pt.svg)

1. O **CloudShell** assina o POST com as credenciais temporárias do usuário. O API Gateway verifica a permissão `execute-api:Invoke`.
2. A **Lambda** formata a conversa e conta os tokens com o tokenizer do próprio modelo. Ela reserva 64 posições para a resposta.
3. O **SageMaker Runtime** recebe o prompt em uma chamada síncrona. A função só pode invocar este endpoint. O resumo volta pelo mesmo caminho.
4. O **S3** fornece os pesos na inicialização do container. O bucket é privado. Os arquivos originais vêm do [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
5. O **CloudWatch** recebe métricas de infraestrutura e logs. Por segurança, um agendamento separado solicita a exclusão do endpoint após 60 minutos.

<details><summary>Mermaid</summary>

```mermaid
flowchart LR
CloudShell -->|SigV4| API[API Gateway] --> Lambda --> SM[SageMaker AI]
S3 --> SM
SM --> CloudWatch
Scheduler -. DeleteEndpoint .-> SM
```

</details>

## Pré-requisitos

- [ ] Entre em uma conta de testes da AWS e selecione **US East (N. Virginia) · us-east-1**. Use uma função que possa gerenciar o bucket S3, os recursos do SageMaker, a HTTP API do API Gateway, Lambda, Scheduler, logs e funções IAM do lab. Ela precisa poder passar essas funções aos serviços, invocar a API e ler métricas. Evite o usuário raiz.
- [ ] Em **Service Quotas → AWS services → Amazon SageMaker**, busque **ml.g5.xlarge for endpoint usage**. É preciso ter uma unidade livre. Se a cota aplicada for zero, pare aqui. A cota não reserva hardware.
- [ ] Use o [CloudShell](https://docs.aws.amazon.com/cloudshell/latest/userguide/welcome.html) padrão com saída para a internet, Git, Python 3, boto3, pip, curl e AWS CLI. Para o modo offline, bastam [Python 3](https://www.python.org/downloads/) e [Git](https://git-scm.com/downloads).

**Custo.** Em 28 de dezembro de 2026, a [tabela de preços da AWS](https://aws.amazon.com/sagemaker/ai/pricing/) retornou US$ 1.408/h para USE1-Host:ml.g5.xlarge. De 30 a 60 minutos de hospedagem custariam cerca de US$ 0,70 a US$ 1,41, mesmo sem chamadas. Acrescente armazenamento, requisições e logs. O temporizador não garante um teto de gastos. Faça a limpeza mesmo se houver falha.

## 1. Prepare o modelo

Abra o ícone de terminal na barra superior do console. Aguarde o prompt. O CloudShell usa a sessão do console. Confira a conta sem compartilhar o resultado.

```bash
git clone https://github.com/higorbarbosa/sagemaker-llm-inference-lab.git
cd sagemaker-llm-inference-lab
ls -1
```

### 1.1. Confira o ambiente e copie os pesos

```bash
aws sts get-caller-identity
aws --version
python3 -c 'import boto3; print(boto3.__version__)'
python3 lab.py prepare
```

O [lab.py](lab.py) transfere os arquivos de uma revisão fixa direto para o S3. Assim, o arquivo de pesos de 3 GB não precisa caber no diretório pessoal do CloudShell. Preserve o arquivo oculto `.session` até a limpeza. Execute um lab por vez nessa pasta.

![Deployment → Amazon S3. Confira os sete objetos, principalmente model.safetensors.](images/01.png)

*Deployment → Amazon S3. Confira os sete objetos, principalmente model.safetensors.*

Quando o prepare terminar, anote o nome do bucket no CloudShell. As telas da AWS mostram uma nova execução do lab. O painel conserva as medições originais, por isso os identificadores e tempos podem variar.

![Saída do prepare no AWS CloudShell.](images/infra-create-cloudshell.png)

*Saída do prepare no AWS CloudShell.*

No S3, abra o bucket e entre em weights/. Procure model.safetensors. Se você encontrar só os arquivos de configuração e do tokenizador, aguarde o fim da transferência antes de iniciar a GPU.

![Os sete arquivos do Qwen no S3.](images/infra-console-s3.png)

*Os sete arquivos do Qwen no S3.*

## 2. Inicie o endpoint com uma GPU

```bash
python3 lab.py start
python3 lab.py api
python3 lab.py status
```

O primeiro comando agenda a exclusão antes de pedir a GPU. O segundo empacota o tokenizer enquanto o endpoint inicia. Repita apenas `status` até aparecer **InService**. Se aparecer **Failed**, leia o motivo e consulte **CloudWatch → Log groups → /aws/sagemaker/Endpoints/** seguido do nome exibido. A ausência de logs no início ainda não indica falha.

Em SageMaker AI → Inference → Models, abra o modelo com sufixo -1. Compare o S3 URI com a pasta que acabou de conferir. A imagem LMI fornece o servidor que vai carregar esses pesos.

![Contêiner LMI e origem dos pesos.](images/infra-console-model.png)

*Contêiner LMI e origem dos pesos.*

Em Endpoint configurations, abra a configuração com o mesmo sufixo. Na linha AllTraffic, confira se há uma única instância ml.g5.xlarge. É aqui que você escolhe o hardware da inferência.

![Variante de produção e quantidade de instâncias.](images/infra-console-variant.png)

*Variante de produção e quantidade de instâncias.*

Em Endpoints, procure o nome exibido pelo comando status. Enquanto aparecer Creating, o SageMaker ainda está preparando o ambiente. Repetir start agora pode atrapalhar a implantação.

![Provisionamento em andamento.](images/infra-console-creating.png)

*Provisionamento em andamento.*

Atualize a página até ver InService. Esse estado confirma que o endpoint está pronto para receber tráfego. Ainda precisamos testar o caminho completo pela API.

![Endpoint pronto para receber chamadas.](images/infra-verify-endpoint.png)

*Endpoint pronto para receber chamadas.*

Agora compare a configuração com o registro da implantação no painel.

![Deployment → LMI container. Comece com uma sequência ativa.](images/02.png)

*Deployment → LMI container. Comece com uma sequência ativa.*

Escolhemos o [LMI com vLLM](https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/vllm_user_guide.html) pelo escalonamento integrado. Com uma imagem própria, também cuidaríamos do servidor, das verificações de saúde e das dependências. Mantenha a versão do LMI indicada para reproduzir esses parâmetros.

![Deployment → Amazon SageMaker AI. Identifique a primeira configuração pelo sufixo -1.](images/03.png)

*Deployment → Amazon SageMaker AI. Identifique a primeira configuração pelo sufixo -1.*

## Dentro do container de inferência

![Como o motor compartilha uma GPU entre requisições.](architecture/engine-pt.png)

*Como o motor compartilha uma GPU entre requisições.* · [SVG editável](architecture/engine-pt.svg)

1. O **DJL Serving** recebe os pedidos. Dez clientes podem estar esperando mesmo com limite de um.
2. O **vLLM** escalona as sequências ativas. Com lotes contínuos, uma vaga liberada pode receber outra requisição. O valor 0,80 orienta a alocação de memória. Ele não define uma meta de 80% de uso do processador da GPU.
3. O **PagedAttention** permite acessar as chaves e os valores em blocos de memória que podem estar separados. Históricos mais longos ainda exigem mais blocos.

## 3. Confira os limites da requisição

No API Gateway, abra a API do lab e acesse Routes → POST /summary. Confira se Authorization mostra IAM (built-in). Abrir a URL no navegador envia um GET sem assinatura e não testa essa rota.

![Autorização da rota POST.](images/infra-console-route.png)

*Autorização da rota POST.*

Veja como a rota aparece no painel.

![Deployment → Amazon API Gateway. O POST exige AWS_IAM.](images/04.png)

*Deployment → Amazon API Gateway. O POST exige AWS_IAM.*

Na função Lambda, abra Configuration → General configuration. Compare o timeout de 28 segundos com o tempo de resposta do modelo. A função pode encerrar a espera mesmo com o endpoint saudável.

![Limites de memória e tempo da função.](images/infra-console-lambda.png)

*Limites de memória e tempo da função.*

No painel, compare a memória reservada para o tokenizador com a configuração da Lambda.

![Deployment → AWS Lambda. A função tem 1.024 MB e timeout de 28 segundos.](images/05.png)

*Deployment → AWS Lambda. A função tem 1.024 MB e timeout de 28 segundos.*

Uma chamada sem assinatura para no gateway. Para testar a próxima camada, use o cliente assinado em [api.py](code/api.py).

```bash
python3 lab.py ask ""
python3 lab.py ask "My replacement keyboard arrived with a broken space bar. Please arrange an exchange."
```

Espere HTTP 400 para o texto vazio. Na segunda chamada, confira se o resumo preserva o defeito e o pedido de troca. [A função](code/handler.py) devolve HTTP 413 se a entrada formatada mais 64 ultrapassar 2.048 tokens.

![Teste de ponta a ponta pelo CloudShell.](images/infra-verify-request.png)

*Teste de ponta a ponta pelo CloudShell.*

Em EventBridge Scheduler → Schedules, procure o nome do lab e confira se o agendamento está Enabled. Compare o horário em UTC com o tempo que falta para os testes. A proteção cobre o endpoint. A limpeza final continua necessária.

![Exclusão agendada do endpoint.](images/infra-console-schedule.png)

*Exclusão agendada do endpoint.*

Antes de iniciar a carga, confira quanto tempo ainda resta no painel.

![Deployment → EventBridge Scheduler. Confira o horário em UTC antes da próxima rodada.](images/06.png)

*Deployment → EventBridge Scheduler. Confira o horário em UTC antes da próxima rodada.*

## 4. Meça a configuração inicial

```bash
python3 code/evidence.py
python3 lab.py run
python3 lab.py metrics
```

A chamada de aquecimento fica fora da conta. Cada um dos cinco primeiros cenários envia dez requisições. O último envia uma entrada grande demais. Guarde os arquivos JSON. Você vai abrir seu relatório no passo 6. Até lá, compare o terminal com a execução abaixo.

![Playground → Baseline. Veja se o resumo permite que o agente tome uma decisão.](images/07.png)

*Playground → Baseline. Veja se o resumo permite que o agente tome uma decisão.*

O segundo cliente tem um histórico longo de rastreamento. Confira o tamanho da entrada antes de comparar os tempos. A instrução e os delimitadores da conversa entram na conta.

![Playground → Long. O histórico aumenta e a resposta continua curta.](images/08.png)

*Playground → Long. O histórico aumenta e a resposta continua curta.*

Ao repetir o histórico três vezes em uma única chamada, ultrapassamos o limite. Uma rejeição rápida distorceria a comparação de latência. Por isso, ela fica separada.

![Playground → Oversized. A Lambda devolve HTTP 413 antes da inferência.](images/09.png)

*Playground → Oversized. A Lambda devolve HTTP 413 antes da inferência.*

Em **Benchmark**, Endpoint mede a ida e volta entre a Lambda e o SageMaker, incluindo a leitura da resposta. Client cobre a chamada HTTP assinada a partir do CloudShell. Nenhuma das duas colunas mede o tempo até o primeiro token.

![Benchmark → Baseline. Um cliente envia dez chamadas curtas em sequência.](images/10.png)

*Benchmark → Baseline. Um cliente envia dez chamadas curtas em sequência.*

Agora imagine cinco agentes ao mesmo tempo. A concorrência dos clientes define quantas chamadas podem estar em andamento. O limite do motor define quantas sequências podem avançar juntas.

![Concurrent → Limit 1. Compare as primeiras e as últimas chamadas.](images/11.png)

*Concurrent → Limit 1. Compare as primeiras e as últimas chamadas.*

Com dez clientes, procure a resposta mais lenta. As linhas seguem a ordem de envio. A última linha pode não ser a mais lenta.

![Burst → Limit 1. Dez requisições disputam uma vaga ativa.](images/12.png)

*Burst → Limit 1. Dez requisições disputam uma vaga ativa.*

Volte para um cliente e altere apenas o conteúdo. O histórico longo exige mais processamento antes do primeiro token de saída. O tamanho da resposta também pode mudar.

![Long → Limit 1. Confira as duas colunas de tokens.](images/13.png)

*Long → Limit 1. Confira as duas colunas de tokens.*

Por fim, alterne chamados curtos e longos. Procure uma solicitação curta que demorou mais do que quando estava sozinha.

![Mixed → Limit 1. Cinco chamados de cada tamanho compartilham o endpoint.](images/14.png)

*Mixed → Limit 1. Cinco chamados de cada tamanho compartilham o endpoint.*

## 5. Altere o limite do escalonador

```bash
python3 lab.py status
python3 lab.py tune
python3 lab.py status
```

Reserve ao menos 25 minutos no temporizador. O lab exclui o primeiro endpoint e cria outro com o mesmo nome. Haverá indisponibilidade. Assim, basta uma unidade de cota, mas as duas rodadas podem usar máquinas físicas diferentes.

![Deployment → Limit 16. Só o limite do lote contínuo muda nos parâmetros do motor.](images/15.png)

*Deployment → Limit 16. Só o limite do lote contínuo muda nos parâmetros do motor.*

Aguarde **InService** novamente. Confira o sufixo antes de enviar tráfego. O limite permite até 16 sequências ativas, mas o cenário mais concorrido usa só dez clientes.

![Amazon SageMaker AI → Limit 16. Confirme a configuração -16.](images/16.png)

*Amazon SageMaker AI → Limit 16. Confirme a configuração -16.*

```bash
python3 code/evidence.py
python3 lab.py run
python3 lab.py metrics
```

## 6. Abra seu relatório

Se faltar a última métrica, aguarde alguns minutos pela atualização do CloudWatch e repita `python3 lab.py metrics`. Em seguida, execute os comandos abaixo.

```bash
python3 replay.py
pwd
```

Selecione **Actions → Download file** no CloudShell. Digite o caminho retornado por `pwd` seguido de `/report.html`. Abra o arquivo localmente. A visualização padrão é somente leitura. Você já pode fazer a limpeza e seguir offline. Para usar o cliente local ao vivo, veja o [guia do código](code/README.md).

![Baseline → Limit 16. Uma requisição sozinha não tem com quem dividir o lote.](images/17.png)

*Baseline → Limit 16. Uma requisição sozinha não tem com quem dividir o lote.*

Compare a rodada de cinco clientes com o passo 4. Uma chamada isolada pode esconder uma mudança importante para a equipe.

![Concurrent → Limit 16. Compare os tempos do cliente e do endpoint.](images/18.png)

*Concurrent → Limit 16. Compare os tempos do cliente e do endpoint.*

Observe a distância entre a resposta mais rápida e a mais lenta quando os dez agentes enviam ao mesmo tempo.

![Burst → Limit 16. Confira os dez códigos HTTP antes de interpretar a vazão.](images/19.png)

*Burst → Limit 16. Confira os dez códigos HTTP antes de interpretar a vazão.*

E o histórico longo quando há só um agente? Compare o tamanho das respostas antes de atribuir uma diferença pequena ao escalonamento.

![Long → Limit 16. A entrada é a mesma da primeira rodada.](images/20.png)

*Long → Limit 16. A entrada é a mesma da primeira rodada.*

A carga mista se aproxima do atendimento. Aqui alternamos dois exemplos fixos para facilitar a reprodução. Em produção, inclua uma amostra maior de chamados distintos.

![Mixed → Limit 16. Confira se os chamados curtos se beneficiaram.](images/21.png)

*Mixed → Limit 16. Confira se os chamados curtos se beneficiaram.*

## 7. Interprete os resultados

Com dez chamados curtos simultâneos, a média passou **de 1515 ms para 927 ms**. Com um cliente, passou de 338 para 334 ms. Compare o conjunto antes de escolher uma configuração.

| Cenário | Média ms 1 → 16 | p95 ms 1 → 16 | Saída tok/s 1 → 16 |
|---|---:|---:|---:|
| Baseline | 338 → 334 | 363 → 346 | 44.41 → 44.89 |
| Concurrent | 1212 → 686 | 2960 → 1548 | 50.6 → 96.74 |
| Burst | 1515 → 927 | 2727 → 1663 | 54.89 → 89.91 |
| Long | 752 → 734 | 780 → 789 | 54.52 → 55.85 |
| Mixed | 2763 → 671 | 4788 → 861 | 58.33 → 323.93 |


Para essa equipe, eu testaria o limite **16** com chamados mais variados. Na carga mista, a média caiu de 2.763 para 671 ms. Com um cliente, quase não mudou. Executamos as configurações em sequência em máquinas distintas. Prompts repetidos, inicializações da Lambda e variações de rede podem influenciar uma amostra pequena. Medimos o sistema inteiro, sem isolar o ganho do vLLM.

![Performance → Mean latency. Azul representa 1 e verde representa 16.](images/22.png)

*Performance → Mean latency. Azul representa 1 e verde representa 16.*

Com dez sucessos, o p95 pelo método do posto mais próximo é o máximo. Uma única chamada pode dominar o resultado. Repita com uma amostra maior antes de definir uma meta de serviço.

![P95 latency. Compare as maiores esperas desta amostra pequena.](images/23.png)

*P95 latency. Compare as maiores esperas desta amostra pequena.*

A vazão divide o total de tokens dos resumos, recontados com o tokenizer, pelo tempo decorrido da rodada. Chamadas simultâneas se sobrepõem. Somar as durações subestimaria a vazão.

![Tokens de saída por segundo entre todos os clientes com sucesso em cada cenário.](images/24.png)

*Tokens de saída por segundo entre todos os clientes com sucesso em cada cenário.*

O [CloudWatch](https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html) registra a infraestrutura em outra frequência. As duas implantações compartilham os nomes de endpoint e variante. Uma média de um minuto pode esconder uma rajada inteira.

![GPUUtilization. Relacione os horários UTC à rodada, e não a chamadas individuais.](images/25.png)

*GPUUtilization. Relacione os horários UTC à rodada, e não a chamadas individuais.*

Mesmo ocioso, o modelo ocupa memória. Compare o gráfico de processamento com a memória alocada antes de decidir se outro modelo caberia.

![GPUMemoryUtilization. Alocação e uso do processador respondem a perguntas diferentes.](images/26.png)

*GPUMemoryUtilization. Alocação e uso do processador respondem a perguntas diferentes.*

O SageMaker pode somar a utilização de CPU entre núcleos. Valores acima de 100% são possíveis. Consulte os valores registrados ao lado das barras.

![CPUUtilization na máquina do modelo, separada da Lambda.](images/27.png)

*CPUUtilization na máquina do modelo, separada da Lambda.*

O processo de inferência também precisa de RAM no servidor. Use a métrica específica de GPU para dimensionar a VRAM.

![MemoryUtilization. Esta é a RAM do servidor.](images/28.png)

*MemoryUtilization. Esta é a RAM do servidor.*

## 8. Planeje conversas mais longas

Em **Memory explorer**, comece com FP16, 16 sequências e 2.048 posições por sequência. Para a [configuração do Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json), a estimativa simplificada de KV em bytes é `2 × 28 camadas × 2 cabeças KV × 128 dimensões × 2 bytes × posições × sequências`. O primeiro 2 representa chaves e valores.

![Memory explorer. A estimativa usa o valor arredondado de 1,5 bilhão de parâmetros.](images/29.png)

*Memory explorer. A estimativa usa o valor arredondado de 1,5 bilhão de parâmetros.*

Altere o contexto para 32.768. A estimativa de KV aumenta dezesseis vezes com os mesmos pesos. Esse é um exercício de planejamento. O endpoint continua limitado a 2.048 posições.

![Simulação de contexto longo. A precisão dos pesos e a do KV são independentes aqui.](images/30.png)

*Simulação de contexto longo. A precisão dos pesos e a do KV são independentes aqui.*

## Paralelismo de tensores e custo de comunicação

![Somente TP = 1 foi executado na AWS. O caminho inferior ilustra uma divisão possível.](architecture/tp-pt.png)

*Somente TP = 1 foi executado na AWS. O caminho inferior ilustra uma divisão possível.* · [SVG editável](architecture/tp-pt.svg)

1. Com **TP = 1**, uma GPU mantém a camada.
2. Com **TP = 2**, operações compatíveis podem dividir uma camada entre dispositivos. Cada GPU processa parte da mesma requisição.
3. Operações coletivas combinam os resultados parciais. Confira a largura de banda entre GPUs e a compatibilidade do modelo antes de aumentar o TP. Réplicas independentes atendem mais pedidos sem dividir o modelo.

![Capacity planner → 70B com 16 bits. Só os pesos exigem cerca de 140 GB.](images/31.png)

*Capacity planner → 70B com 16 bits. Só os pesos exigem cerca de 140 GB.*

Selecione quatro dispositivos. Mesmo com divisão perfeita, seriam 35 GB por GPU, acima dos 24 GB nominais do simulador.

![Divisão entre quatro GPUs. Confira o valor ao lado da barra saturada.](images/32.png)

*Divisão entre quatro GPUs. Confira o valor ao lado da barra saturada.*

Teste oito. Com 17,5 GB por dispositivo, os pesos parecem caber. Ainda faltam ativações, buffers de comunicação, KV cache e o consumo do runtime.

![Divisão entre oito GPUs. Esta tela não prevê latência.](images/33.png)

*Divisão entre oito GPUs. Esta tela não prevê latência.*

Reduza a precisão dos pesos para quatro bits e selecione duas GPUs. Antes de adotar quantização, valide o checkpoint, os kernels disponíveis e a qualidade dos resumos de chamados difíceis.

![Divisão entre duas GPUs com pesos de 4 bits. Nenhum modelo quantizado foi implantado.](images/34.png)

*Divisão entre duas GPUs com pesos de 4 bits. Nenhum modelo quantizado foi implantado.*

## 9. Limpe os recursos

Baixe o relatório antes de sair do CloudShell. Na mesma pasta, execute o comando abaixo. A limpeza esvazia o bucket criado pelo lab. Não guarde outros dados nele.

```bash
python3 lab.py clean
```

Aguarde **Endpoint absent** e a mensagem final de remoção. Em **SageMaker AI → Inference → Endpoints**, procure pelo nome exibido. Confira a remoção das configurações, modelos, HTTP API, função, funções IAM, agendamento, bucket e grupos de logs. As métricas do CloudWatch expiram separadamente. Se houver interrupção, preserve `.session`, corrija o erro indicado e repita a limpeza. Fechar a aba não exclui recursos.

Confira as duas mensagens finais no CloudShell. Endpoint absent confirma a remoção da instância hospedada. A mensagem seguinte registra o fim da limpeza dos recursos auxiliares.

![Fim da limpeza no CloudShell.](images/infra-cleanup-cloudshell.png)

*Fim da limpeza no CloudShell.*

## Solução de problemas

* **InsufficientInstanceCapacity.** Nossa tentativa inicial na G6 falhou mesmo com cota disponível. A AWS não conseguiu alocar o hardware. Limpamos os recursos e usamos G5 nas duas configurações. Aguarde o fim do provisionamento e faça a limpeza antes de repetir. Aumentar a cota por si só não resolve a falta de capacidade.
* **ResourceLimitExceeded.** Confira o uso atual e a cota regional de endpoints. A cota de treinamento não vale para hospedagem.
* **HTTP 403 ou 502.** Em caso de 403, confira as permissões do cliente e a região. Se receber 502, verifique os logs da Lambda e o estado do endpoint. Mantenha a autenticação ativa.
* **Demora ao iniciar.** Os 900 segundos de verificação de saúde se aplicam à inicialização do container, não ao provisionamento inteiro. Durante a criação, o serviço pode recusar a exclusão. Mantenha o comando de limpeza em execução e confirme a remoção depois.

## Dicas para o exame

* **Um modelo excede a VRAM.** Avalie quantização ou paralelismo de tensores. Aumentar as réplicas ainda exige uma cópia completa por réplica.
* **Pedidos se acumulam sob carga.** Meça a vazão e a latência de cauda com lotes contínuos antes de adicionar instâncias.
* **Históricos longos esgotam o cache.** Revise o limite de tokens e as sequências ativas. Quantizar só os pesos não reduz o KV cache em FP16.

## Resumo

O SupportLens separa três decisões. Confira se o resumo é fiel, ajuste o escalonamento com tráfego concorrente e dimensione a memória para as conversas mais longas permitidas. Mudar o limite do lote atua diretamente apenas na segunda decisão.
