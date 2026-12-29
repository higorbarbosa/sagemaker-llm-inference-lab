# Hands-on | Deploying and optimizing LLMs on Amazon SageMaker AI with LMI and vLLM

[Português (Brasil)](README.pt-BR.md) · **SupportLens** · AIP-C01 · Skill 2.2.2

When you host a language model, getting the first answer is a useful milestone. The next question is what happens when ten people need an answer at the same time. Even if the weights fit comfortably on a GPU, those requests still compete for memory and compute.

## Meet SupportLens

SupportLens helps support agents hand off tickets at shift change. It condenses each conversation into one sentence so the next agent knows where to pick up.

One customer just received a keyboard with a broken space bar. Another has waited 65 days for a replacement. The summaries might be equally short, but how much does the model have to read in each case?

We’ll keep the model and GPU instance fixed and change the rolling batch limit from 1 to 16. Compare the wait for a single agent with the wait when the whole team requests summaries at once.

[Recorded requests](sample/16.json) · [Standalone HTML report](report.html) (download and open locally) · [Code guide](code/README.md)

#### Explore the project

📂 **sagemaker-llm-inference-lab/**<br>
├─ 📄 [`lab.py`](lab.py) — manages the endpoint<br>
├─ 📄 [`code/handler.py`](code/handler.py) — handles requests<br>
└─ 📄 [`replay.py`](replay.py) — builds a local report

☁️ **What will we create on AWS?**

The `lab.py prepare` command stages model files in S3. The start step launches a billable SageMaker GPU endpoint. The api step adds API Gateway and Lambda for inference.

**Two ways to follow along.** Allow 35–60 minutes for AWS, depending on provisioning. For a free 10-minute replay, clone the repo in step 1 on your computer, run `python3 replay.py` and open `report.html`. Use the tab names in the captions as you read.

## Signed inference with API Gateway, Lambda and SageMaker AI

![Follow a ticket from CloudShell to the A10G GPU.](architecture/flow-en.png)

*Follow a ticket from CloudShell to the A10G GPU.* · [Editable SVG](architecture/flow-en.svg)

1. **CloudShell** signs a POST with the caller’s temporary credentials. API Gateway checks `execute-api:Invoke`.
2. **Lambda** formats the conversation and counts tokens with the model’s own tokenizer. It reserves 64 positions for the answer.
3. **SageMaker Runtime** receives the prompt synchronously. The function can invoke only this endpoint. The summary returns along the same path.
4. **S3** supplies the weights when SageMaker starts the container. The bucket stays private. The original files come from [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
5. **CloudWatch** receives infrastructure metrics and logs. A separate schedule requests endpoint deletion after 60 minutes as a safeguard.

<details><summary>Mermaid</summary>

```mermaid
flowchart LR
CloudShell -->|SigV4| API[API Gateway] --> Lambda --> SM[SageMaker AI]
S3 --> SM
SM --> CloudWatch
Scheduler -. DeleteEndpoint .-> SM
```

</details>

## Prerequisites

- [ ] Sign in to a sandbox AWS account and select **US East (N. Virginia) · us-east-1**. Use a role allowed to manage the lab’s S3 bucket, SageMaker resources, API Gateway HTTP API, Lambda, Scheduler, logs and IAM roles, pass those roles, invoke the API and read metrics. Avoid root.
- [ ] In **Service Quotas → AWS services → Amazon SageMaker**, search for **ml.g5.xlarge for endpoint usage**. You need one unused unit. Stop if the applied quota is zero. A quota does not reserve hardware.
- [ ] Use standard [CloudShell](https://docs.aws.amazon.com/cloudshell/latest/userguide/welcome.html) with outbound internet, Git, Python 3, boto3, pip, curl and AWS CLI. For offline replay only, use [Python 3](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).

**Budget.** On December 28, 2026 the [AWS price list](https://aws.amazon.com/sagemaker/ai/pricing/) returned USD 1.408/hour for USE1-Host:ml.g5.xlarge. At that rate 30–60 minutes cost about USD 0.70–1.41 for hosting alone, even with no requests. Allow extra for storage, requests and logs. The timer is best effort, not a spending cap. Run cleanup even on failure.

## 1. Prepare the model

Open the terminal icon in the console header. Wait for the prompt. CloudShell uses your console session. Check the account privately before proceeding.

```bash
git clone https://github.com/higorbarbosa/sagemaker-llm-inference-lab.git
cd sagemaker-llm-inference-lab
ls -1
```

### 1.1. Check the environment and copy the weights

```bash
aws sts get-caller-identity
aws --version
python3 -c 'import boto3; print(boto3.__version__)'
python3 lab.py prepare
```

[lab.py](lab.py) streams the pinned files into S3 so the 3 GB weight file never has to fit in your CloudShell home directory. Keep the hidden `.session` file until cleanup. Use this directory for one run at a time.

![Deployment → Amazon S3. Check all seven objects, especially model.safetensors.](images/01.png)

*Deployment → Amazon S3. Check all seven objects, especially model.safetensors.*

When prepare finishes, note the bucket name in CloudShell. The AWS screenshots follow a fresh deployment. The dashboard retains the original benchmark, so IDs and timings will differ.

![CloudShell preparation log.](images/infra-create-cloudshell.png)

*CloudShell preparation log.*

Open weights/ in the S3 bucket. If you see only configuration and tokenizer files, wait for model.safetensors before starting the GPU.

![All seven Qwen files in S3.](images/infra-console-s3.png)

*All seven Qwen files in S3.*

## 2. Start a single-GPU endpoint

```bash
python3 lab.py start
python3 lab.py api
python3 lab.py status
```

The first command schedules deletion before it requests hardware. The second packages the tokenizer while the endpoint starts. Repeat only `status` until **InService**. If it says **Failed**, read the reason and check **CloudWatch → Log groups → /aws/sagemaker/Endpoints/** followed by the printed name. An empty log list early in provisioning is inconclusive.

In SageMaker AI → Inference → Models, open the -1 model. Match its S3 URI to the folder you checked. The LMI image supplies the server that loads those weights.

![LMI image and weight location.](images/infra-console-model.png)

*LMI image and weight location.*

Open the matching entry under Endpoint configurations. Check that AllTraffic specifies one ml.g5.xlarge instance. This is where the deployment selects the hardware.

![Production variant and instance count.](images/infra-console-variant.png)

*Production variant and instance count.*

Find the name printed by status under Endpoints. Creating means SageMaker is still provisioning the environment. Keep checking status instead of running start again.

![Endpoint provisioning in progress.](images/infra-console-creating.png)

*Endpoint provisioning in progress.*

Refresh until you see InService. The endpoint can now accept traffic. A request through the API will test the rest of the path.

![Endpoint ready for traffic.](images/infra-verify-endpoint.png)

*Endpoint ready for traffic.*

Now compare the configuration with the deployment recorded in the dashboard.

![Deployment → LMI container. Start with one active sequence.](images/02.png)

*Deployment → LMI container. Start with one active sequence.*

We chose [LMI with vLLM](https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/vllm_user_guide.html) for its built-in request scheduler. A custom container would also make us responsible for the server, health checks and dependency updates. Keep the pinned LMI release when reproducing these options.

![Deployment → Amazon SageMaker AI. Identify the first configuration by its -1 suffix.](images/03.png)

*Deployment → Amazon SageMaker AI. Identify the first configuration by its -1 suffix.*

## Inside the inference container

![How the engine shares a GPU across requests.](architecture/engine-en.png)

*How the engine shares a GPU across requests.* · [Editable SVG](architecture/engine-en.svg)

1. **DJL Serving** accepts requests. Ten clients can be waiting even with a limit of one.
2. **vLLM** schedules active sequences. Continuous batching lets new work take a slot when another request finishes. The memory utilization target of 0.80 guides allocation. It is not an 80% GPU compute target.
3. **PagedAttention** lets attention read cached keys and values from blocks that need not be contiguous. Longer histories still need more blocks.

## 3. Check the request boundaries

In API Gateway, open Routes → POST /summary. Look for IAM (built-in) under Authorization. Opening the URL in a browser sends an unsigned GET and will not test this route.

![IAM on the POST route.](images/infra-console-route.png)

*IAM on the POST route.*

Compare the route with the dashboard entry.

![Deployment → Amazon API Gateway. The POST requires AWS_IAM.](images/04.png)

*Deployment → Amazon API Gateway. The POST requires AWS_IAM.*

In Lambda → Configuration → General configuration, check the 28-second timeout. The function can time out even when the endpoint is healthy.

![Lambda memory and timeout.](images/infra-console-lambda.png)

*Lambda memory and timeout.*

Compare the memory allocated to the tokenizer in the dashboard with the Lambda configuration.

![Deployment → AWS Lambda. The function has 1,024 MB and a 28-second timeout.](images/05.png)

*Deployment → AWS Lambda. The function has 1,024 MB and a 28-second timeout.*

An unsigned request stops at the gateway. To test the next boundary, use the signed client in [api.py](code/api.py).

```bash
python3 lab.py ask ""
python3 lab.py ask "My replacement keyboard arrived with a broken space bar. Please arrange an exchange."
```

Expect HTTP 400 for the empty string. For the second request, check whether the answer preserves the defect and the requested exchange. [The handler](code/handler.py) returns HTTP 413 if the formatted input plus 64 exceeds 2,048 tokens.

![End-to-end request in CloudShell.](images/infra-verify-request.png)

*End-to-end request in CloudShell.*

In EventBridge Scheduler → Schedules, check for Enabled and compare the UTC deletion time with your test window. The schedule protects the endpoint. Run cleanup for the other resources.

![Scheduled endpoint deletion.](images/infra-console-schedule.png)

*Scheduled endpoint deletion.*

Before starting the load test, check the remaining time in the dashboard.

![Deployment → EventBridge Scheduler. Check the UTC deadline before the next run.](images/06.png)

*Deployment → EventBridge Scheduler. Check the UTC deadline before the next run.*

## 4. Run the baseline

```bash
python3 code/evidence.py
python3 lab.py run
python3 lab.py metrics
```

The warm-up request is excluded. Each of the first five scenarios then sends ten requests. The final scenario sends one oversized input. Keep the JSON files locally. You’ll open your own report in step 6. Until then, compare your terminal with the recorded run below.

![Playground → Baseline. Check whether the agent can act on the summary.](images/07.png)

*Playground → Baseline. Check whether the agent can act on the summary.*

The second customer has a long tracking history. Check the input count before comparing elapsed times. The prompt includes the instruction and chat markers.

![Playground → Long. The support history grows while the answer stays short.](images/08.png)

*Playground → Long. The support history grows while the answer stays short.*

Repeat the long ticket three times in one request and you cross the input budget. A fast rejection would skew the latency comparison, so we keep it separate.

![Playground → Oversized. HTTP 413 comes from Lambda before inference.](images/09.png)

*Playground → Oversized. HTTP 413 comes from Lambda before inference.*

In **Benchmark**, Endpoint measures the Lambda round trip to SageMaker, including the response read. Client covers the signed HTTP call from CloudShell. Neither is time to first token.

![Benchmark → Baseline. One client sends ten short requests in sequence.](images/10.png)

*Benchmark → Baseline. One client sends ten short requests in sequence.*

Now let five agents ask at once. Client concurrency controls how many calls are in flight. The engine limit controls how many sequences can progress together.

![Concurrent → Limit 1. Compare the first and last requests.](images/11.png)

*Concurrent → Limit 1. Compare the first and last requests.*

At ten clients, look at the slowest response. The rows follow submission order, so the last row need not be the slowest.

![Burst → Limit 1. All ten requests compete for one active slot.](images/12.png)

*Burst → Limit 1. All ten requests compete for one active slot.*

Return to one client and change only the ticket content. Longer prompts increase the work required before the first output token, while output length can also change.

![Long → Limit 1. Check both token columns.](images/13.png)

*Long → Limit 1. Check both token columns.*

Finally, alternate short and long tickets. Look for a short request that takes longer than it did in isolation.

![Mixed → Limit 1. Five tickets of each length share the endpoint.](images/14.png)

*Mixed → Limit 1. Five tickets of each length share the endpoint.*

## 5. Change the scheduler limit

```bash
python3 lab.py status
python3 lab.py tune
python3 lab.py status
```

Allow at least 25 minutes on the timer. The lab removes the first endpoint before creating the next one with the same name. Expect downtime. This keeps the single-instance quota sufficient. It also means the two runs may use different physical hosts.

![Deployment → Limit 16. Only the rolling batch limit changes in the engine settings.](images/15.png)

*Deployment → Limit 16. Only the rolling batch limit changes in the engine settings.*

Wait for **InService** again. Confirm the suffix before submitting traffic. A limit of 16 permits up to 16 active sequences, but our busiest test has only ten clients.

![Amazon SageMaker AI → Limit 16. Confirm the -16 configuration.](images/16.png)

*Amazon SageMaker AI → Limit 16. Confirm the -16 configuration.*

```bash
python3 code/evidence.py
python3 lab.py run
python3 lab.py metrics
```

## 6. Open your report

If the last metric is missing, allow a few minutes for CloudWatch and repeat `python3 lab.py metrics`. Then run the following commands.

```bash
python3 replay.py
pwd
```

Choose **Actions → Download file** in CloudShell. Enter the path returned by `pwd` followed by `/report.html`. Open it locally. The default view is read-only. You can clean up now and continue offline. For a live local client see [the code guide](code/README.md).

![Baseline → Limit 16. A single request has no neighbors to batch with.](images/17.png)

*Baseline → Limit 16. A single request has no neighbors to batch with.*

Compare the five-client run against step 4. A single client can miss a change that matters to the whole support team.

![Concurrent → Limit 16. Read client time alongside endpoint time.](images/18.png)

*Concurrent → Limit 16. Read client time alongside endpoint time.*

Look for the spread between the fastest and slowest response when all ten agents submit at once.

![Burst → Limit 16. Check all ten HTTP codes before interpreting throughput.](images/19.png)

*Burst → Limit 16. Check all ten HTTP codes before interpreting throughput.*

What happens to the long history when there is only one agent? Compare the output lengths before attributing a small difference to scheduling.

![Long → Limit 16. The input is unchanged from the first run.](images/20.png)

*Long → Limit 16. The input is unchanged from the first run.*

Mixed traffic is closer to the support desk. Here we alternate two fixed examples for reproducibility. A production test should include a larger sample of distinct tickets.

![Mixed → Limit 16. Check whether the short requests benefited.](images/21.png)

*Mixed → Limit 16. Check whether the short requests benefited.*

## 7. Interpret the results

With ten simultaneous short tickets the mean went from **1515 ms to 927 ms**. For one client it went from 338 to 334 ms. Compare the full pattern before choosing a configuration.

| Scenario | Mean ms 1 → 16 | p95 ms 1 → 16 | Output tok/s 1 → 16 |
|---|---:|---:|---:|
| Baseline | 338 → 334 | 363 → 346 | 44.41 → 44.89 |
| Concurrent | 1212 → 686 | 2960 → 1548 | 50.6 → 96.74 |
| Burst | 1515 → 927 | 2727 → 1663 | 54.89 → 89.91 |
| Long | 752 → 734 | 780 → 789 | 54.52 → 55.85 |
| Mixed | 2763 → 671 | 4788 → 861 | 58.33 → 323.93 |


For this desk I would test **16** with a wider mix of tickets. Mean latency for the mixed burst fell from 2,763 to 671 ms, while the single-client result barely changed. We ran the profiles sequentially on separate hosts. Repeated prompts, cold Lambda environments and network variation can all affect a small run. This comparison measures the entire system, not an isolated vLLM speedup.

![Performance → Mean latency. Blue represents 1 and green represents 16.](images/22.png)

*Performance → Mean latency. Blue represents 1 and green represents 16.*

For ten successful calls the nearest-rank p95 is the maximum. One outlier can dominate the result. Repeat with a longer run before setting a service objective.

![P95 latency. Compare the worst waits in this small sample.](images/23.png)

*P95 latency. Compare the worst waits in this small sample.*

Output rate divides the total number of tokens in the returned summaries, counted again with the tokenizer, by elapsed wall time. Concurrent request durations overlap. Adding them would understate throughput.

![Output tokens/s across all successful clients in each scenario.](images/24.png)

*Output tokens/s across all successful clients in each scenario.*

[CloudWatch](https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html) reports infrastructure metrics at a different cadence. Both deployments share endpoint and variant names. A one-minute average can miss a brief burst entirely.

![GPUUtilization. Match UTC times to the run rather than individual calls.](images/25.png)

*GPUUtilization. Match UTC times to the run rather than individual calls.*

An idle model still occupies memory. Compare the compute graph with allocated memory before deciding whether another model could fit.

![GPUMemoryUtilization. Allocation and compute activity answer different questions.](images/26.png)

*GPUMemoryUtilization. Allocation and compute activity answer different questions.*

SageMaker can sum CPU utilization across cores. A reading above 100% is possible. The chart labels show the recorded values.

![CPUUtilization on the host, separate from Lambda.](images/27.png)

*CPUUtilization on the host, separate from Lambda.*

The host also needs RAM for the serving process. Do not use this last graph to size GPU memory.

![MemoryUtilization. This is host RAM.](images/28.png)

*MemoryUtilization. This is host RAM.*

## 8. Plan for longer conversations

In **Memory explorer**, begin with FP16, 16 sequences and 2,048 positions each. For the [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json), the simplified KV estimate in bytes is `2 × 28 layers × 2 KV heads × 128 dimensions × 2 bytes × positions × sequences`. The first 2 counts keys and values.

![Memory explorer. The nominal 1.5B parameter count rounds the weight estimate.](images/29.png)

*Memory explorer. The nominal 1.5B parameter count rounds the weight estimate.*

Change context to 32,768. The KV estimate grows sixteenfold with unchanged weights. This is a planning exercise. The live endpoint still accepts only 2,048 positions.

![Long-context simulation. Weight precision and KV precision are independent here.](images/30.png)

*Long-context simulation. Weight precision and KV precision are independent here.*

## Tensor parallelism and the cost of communication

![Only TP = 1 ran on AWS. The lower path illustrates a possible split.](architecture/tp-en.png)

*Only TP = 1 ran on AWS. The lower path illustrates a possible split.* · [Editable SVG](architecture/tp-en.svg)

1. With **TP = 1** one GPU holds the layer.
2. With **TP = 2** compatible operations can split a layer across devices. Each processes part of the same request.
3. Collective operations combine partial results. Check interconnect bandwidth and model compatibility before increasing TP. Adding independent replicas instead serves more requests without splitting one model.

![Capacity planner → 70B at 16 bits. The weights alone need about 140 GB.](images/31.png)

*Capacity planner → 70B at 16 bits. The weights alone need about 140 GB.*

Select four devices. Even a perfectly even split needs 35 GB per GPU, above the nominal 24 GB in the planner.

![Four-way split. Check the number next to the saturated bar.](images/32.png)

*Four-way split. Check the number next to the saturated bar.*

Try eight. At 17.5 GB per device the weights alone fit on paper. Activations, communication buffers, KV cache and runtime overhead still need room.

![Eight-way split. This view makes no latency prediction.](images/33.png)

*Eight-way split. This view makes no latency prediction.*

Reduce the weight precision to four bits and choose two GPUs. Before using quantization, validate the exact checkpoint, supported kernels and summary quality on difficult tickets.

![Two-way split with 4-bit weights. No quantized model was deployed.](images/34.png)

*Two-way split with 4-bit weights. No quantized model was deployed.*

## 9. Clean up

Download the report before leaving CloudShell. From the same directory, run the command below. It deletes only the generated lab bucket and its contents, so never put unrelated data there.

```bash
python3 lab.py clean
```

Wait for **Endpoint absent** and the final removal message. In **SageMaker AI → Inference → Endpoints**, search for the printed name. Verify the matching endpoint configurations, models, HTTP API, function, roles, schedule, bucket and log groups are gone. CloudWatch metrics age out separately. If deletion is interrupted, retain `.session`, resolve the reported error and repeat cleanup. Never rely on closing the tab.

Read both final lines in CloudShell. Endpoint absent confirms the hosted endpoint is gone. The next line reports cleanup of the supporting resources.

![Cleanup confirmation in CloudShell.](images/infra-cleanup-cloudshell.png)

*Cleanup confirmation in CloudShell.*

## Troubleshooting

* **InsufficientInstanceCapacity.** Our first attempt on G6 failed despite an available quota. AWS could not allocate the requested hardware. We cleaned up and ran both profiles on G5. Wait for a terminal state, then clean up before retrying. A quota increase alone will not fix a capacity shortage.
* **ResourceLimitExceeded.** Check current usage and the regional endpoint quota. A training quota does not apply to hosting.
* **HTTP 403 or 502.** For 403 check the caller’s permissions and region. For 502 inspect the Lambda logs and confirm the endpoint is in service. Do not disable authentication to troubleshoot.
* **Startup delay.** The 900-second health check applies to container startup, not to the entire provisioning window. During creation the service can reject deletion. Keep the cleanup command running and confirm removal afterwards.

## Exam tips

* **One model exceeds VRAM.** Evaluate quantization or tensor parallelism. More replicas still require a complete copy on each replica.
* **Requests queue under load.** Measure concurrent throughput and tail latency with continuous batching before scaling out.
* **Long histories exhaust cache.** Review token budgets and active sequences. Weight quantization alone does not shrink an FP16 KV cache.

## Summary

SupportLens gives the team three separate decisions. Test the summary for accuracy, tune scheduling against concurrent traffic and size memory for the longest allowed conversations. Changing the batch limit addresses only the second decision directly.
