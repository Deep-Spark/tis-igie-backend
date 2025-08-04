[TOC]



# TIS IGIE Backend Features

## TIS官方主要feature
[Triton Inference Server Main Features](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html)
![](figure/official_features.png)

## TIS IGIE Backend feature list
下表为当前TIS IGIE Backend各features的状态

| Features                                                     | 是否支持 | 是否有例子 | 说明                                                         |
| ------------------------------------------------------------ | -------- | ---------- | ------------------------------------------------------------ |
| multiple deep learning frameworks                            | 支持     | 有         | 当前backend，仅支持igie编译后的推理文件，有demos及测试脚本   |
| multiple machine learning frameworks                         | 暂不支持 | 无         | 官方有FIL Backend，可随时porting进来                         |
| Concurrent model execution                                   | 支持     | 有         | 支持多GPU及单GPU多stream的并发模型执行                       |
| Dynamic batching                                             | 支持     | 有         | 在backend/examples有demos                                    |
| Sequence batching and implicit state management for stateful models | 待确定     | 无         | 需要添加例子，编写配置文件进行测试，这部分功用主要在tritonserver |
| Provides Backend API that allows adding custom backends and pre/post processing operations | 支持   | 有        | 在backend/examples有demos，但需要客户自己添加前后处理逻辑 |
| Model pipelines using Ensembling or Business Logic Scripting (BLS) | 暂不支持 | 无         |                                                              |
| HTTP/REST and GRPC inference protocols based on the community developed KServe protocol | 部分支持 | 有         | 目前支持HTTP协议，GRPC协议有问题(bug修复后可支持)            |
| A C API and Java API allow Triton to link directly into your application for edge and other ... | 支持     | 有         | 当前tritonserver支持该功能，当前igie backend里有使用到这些API。 |
| Metrics indicating GPU utilization, server throughput, server latency, and more | 支持     | 有      | 当前tritonserver支持该功能，属于GCGM功能范畴，有测试命令     |

# 通俗化理解各features

## **Supports multiple deep learning frameworks**

支持多深度学习框架指的是它有一些已经实现好的backend可以直接用(OnnxRuntime, TensorRT等)，当前实现的igie backend，仅支持IGIE推理引擎的模型文件。

## **Supports multiple machine learning frameworks**

支持多机器学习框架是指，它有一个叫FIL的backend，可以用来部署tree-based model(可由XGBoost，LightGBM，Scikit-Learn等生成)。https://github.com/triton-inference-server/fil_backend

## **Concurrent model execution**

支持并发模型执行，通过创建多个modelinstance来实现(多GPU及单GPU多Stream流)。

## **Dynamic batching**

支持动态batch是tritonserver又一大特性，是为了兼顾推理性能和吞吐量，当大量client并发请求时，效果比较明显。以resnet50为例，其支持动态batch的config.pbtxt配置为:

```
name: "resnet50"
backend: "igie"

max_batch_size: 16
dynamic_batching {
  max_queue_delay_microseconds: 1000000
}

input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }
]
output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [1000]
  }
]
instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }
]
```

这里设置max_batch_size=16，意思是模型最大只能处理16batch的输入。max_queue_delay_microseconds=1000000，表示服务器最长等待1秒。

结合以上两个参数解释一下，当前resnet50模型支持动态batch，server尝试把多个小batch request拼凑成一个大batch，丢给模型处理，服务器等待各request的最大时长为max_queue_delay_microseconds。

比如有两个client，client A发送5batch数据，client B发送6batch数据，由于A和B加在一起batch=11 < 16，且1秒内不再有来自其它client的request了，1秒后，server会把这两个batch合成一个11batch，送给模型处理。server端处理效果如下:

```
I0509 08:54:49.279175 12459 infer_request.cc:729] [request id: <id_unknown>] prepared: [0x0x7f36b00022f0] request id: , model: resnet50, requested version: -1, actual version: 1, flags: 0x0, correlation id: 0, batch size: 5, priority: 0, timeout (us): 0
original inputs:
[0x0x7f36b0002860] input: input, type: FP32, original shape: [5,3,224,224], batch + shape: [5,3,224,224], shape: [3,224,224]
override inputs:
inputs:
[0x0x7f36b0002860] input: input, type: FP32, original shape: [5,3,224,224], batch + shape: [5,3,224,224], shape: [3,224,224]
original requested outputs:
requested outputs:
output

I0509 08:54:49.281862 12459 http_server.cc:3372] HTTP request: 2 /v2/models/resnet50/infer
I0509 08:54:49.281958 12459 infer_request.cc:729] [request id: <id_unknown>] prepared: [0x0x7f36b0002b50] request id: , model: resnet50, requested version: -1, actual version: 1, flags: 0x0, correlation id: 0, batch size: 6, priority: 0, timeout (us): 0
original inputs:
[0x0x7f36b0002ee0] input: input, type: FP32, original shape: [6,3,224,224], batch + shape: [6,3,224,224], shape: [3,224,224]
override inputs:
inputs:
[0x0x7f36b0002ee0] input: input, type: FP32, original shape: [6,3,224,224], batch + shape: [6,3,224,224], shape: [3,224,224]
original requested outputs:
requested outputs:
output

I0509 08:54:50.279451 12459 igie.cc:209] model resnet50, instance resnet50_0, executing 2 requests
I0509 08:54:50.279535 12459 pinned_memory_manager.cc:161] pinned memory allocation: size 6623232, addr 0x7f376d382090
input expect 9633792 bytes, but received 6623232 bytes, which will padding zero in it.
I0509 08:54:50.730406 12459 infer_response.cc:167] add response output: output: output, type: FP32, shape: [5,1000]
I0509 08:54:50.730449 12459 http_server.cc:1118] HTTP using buffer for: 'output', size: 20000, addr: 0x7f367dec9330
I0509 08:54:50.730469 12459 infer_response.cc:167] add response output: output: output, type: FP32, shape: [6,1000]
I0509 08:54:50.730479 12459 http_server.cc:1118] HTTP using buffer for: 'output', size: 24000, addr: 0x7f367ded1340
```

最核心的就是这两句:

```
I0509 08:54:50.279451 12459 igie.cc:209] model resnet50, instance resnet50_0, executing 2 requests
I0509 08:54:50.279535 12459 pinned_memory_manager.cc:161] pinned memory allocation: size 6623232, addr 0x7f376d382090
```

我们看到，模型正在处理2个requests，我们发送的是fp32的(3, 224, 224)的数据，5+6=11batch数据，占用11 * 3 * 224 * 224 * 4 = 6623232，正好等于其malloc buffer大小，可见，其把两个batch拼在了一起。



再比如同样两个client，client A发送6batch数据，client B发送15batch数据，由于A和B加在一起batch=21 < 16，由于模型每次最大只能处理16batch，server只能分别处理这两个batch，即先处理6batch，再处理15batch。server端处理效果如下:

```
I0509 08:54:50.764286 12459 infer_request.cc:729] [request id: <id_unknown>] prepared: [0x0x7f36b0001cf0] request id: , model: resnet50, requested version: -1, actual version: 1, flags: 0x0, correlation id: 0, batch size: 6, priority: 0, timeout (us): 0
original inputs:
[0x0x7f36b0002240] input: input, type: FP32, original shape: [6,3,224,224], batch + shape: [6,3,224,224], shape: [3,224,224]
override inputs:
inputs:
[0x0x7f36b0002240] input: input, type: FP32, original shape: [6,3,224,224], batch + shape: [6,3,224,224], shape: [3,224,224]
original requested outputs:
requested outputs:
output

I0509 08:54:50.832167 12459 http_server.cc:3372] HTTP request: 2 /v2/models/resnet50/infer
I0509 08:54:50.832333 12459 infer_request.cc:729] [request id: <id_unknown>] prepared: [0x0x7f36b0002940] request id: , model: resnet50, requested version: -1, actual version: 1, flags: 0x0, correlation id: 0, batch size: 15, priority: 0, timeout (us): 0
original inputs:
[0x0x7f36b0002e90] input: input, type: FP32, original shape: [15,3,224,224], batch + shape: [15,3,224,224], shape: [3,224,224]
override inputs:
inputs:
[0x0x7f36b0002e90] input: input, type: FP32, original shape: [15,3,224,224], batch + shape: [15,3,224,224], shape: [3,224,224]
original requested outputs:
requested outputs:
output

I0509 08:54:50.832485 12459 igie.cc:209] model resnet50, instance resnet50_0, executing 1 requests
input expect 9633792 bytes, but received 3612672 bytes, which will padding zero in it.
I0509 08:54:50.849735 12459 infer_response.cc:167] add response output: output: output, type: FP32, shape: [6,1000]
I0509 08:54:50.849780 12459 http_server.cc:1118] HTTP using buffer for: 'output', size: 24000, addr: 0x7f367dec9330
I0509 08:54:50.849844 12459 http_server.cc:1192] HTTP release: size 24000, addr 0x7f367dec9330
I0509 08:54:51.832578 12459 igie.cc:209] model resnet50, instance resnet50_0, executing 1 requests
input expect 9633792 bytes, but received 9031680 bytes, which will padding zero in it.
I0509 08:54:51.851037 12459 infer_response.cc:167] add response output: output: output, type: FP32, shape: [15,1000]
I0509 08:54:51.851091 12459 http_server.cc:1118] HTTP using buffer for: 'output', size: 60000, addr: 0x7f367dec9330
I0509 08:54:51.851174 12459 http_server.cc:1192] HTTP release: size 60000, addr 0x7f367dec9330
```

可以看到，模型做了两次executing 1 requests，可见其是把两个batch分别处理的。

## **Sequence batching and implicit state management for stateful models**

在理解这个features前，首先要理解stateless/stateful model，所谓stateless model，即无状态模型，都有哪些呢？像图像分类/图像检测类模型，每次推理都是独立的，模型不保存中间状态；对于一些含有RNN(LSTM/GRU)单元的模型，我们知道，其内部要进行状态迭代的，模型每次推理时，这个状态是存在的，但推理结束后，状态也不保存了，这种模型，tritonserver也把它视为无状态模型，这点很重要，还要注意的是，RNN模型虽然被看成无状态的，但是不能用dynamic batcher进行调度了，也好理解，因为dynamic batch时，可能会padding 0，这会扰乱其内部状态。然后就是stateful model了，有状态模型是指模型的状态会在不同的推理请求之间保存下来，近些年的NLP模型就是这种，比如你与GPT对话，GPT会记住你之前问的问题:

![](figure/chat_gpt.png)

然后这个feature就是说，这个Sequence batching机制对stateful models也是支持的，那到底是用什么方法来保证的呢，这个有点复杂，在模型端要进行一系列配置，同时，在client inference requests时，还要添加correlation ID信息。这块详细内容见:

https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html#stateless-models

## **Provides Backend API that allows adding custom backends and pre/post processing operations**

模型推理前后，其输入输出数据往往需要进行前后处理，这部分工作可以在client端或server端实现，各有优点，简单总结下:

在client端实现，可以减少server压力，而且client端处理后的数据，其通信带宽往往更小，坏处是，增加client端的计算量；

在server端实现，可以减少client端压力，client端可以直接把原始数据丢过来，全部交给server来处理，真正实现end2end推理，坏处就是，增加server的压力，而且用于A模型的前后处理程序往往并不适用于B模型，而且一旦前后处理程序在server端固化，client想改配置，往往比较麻烦；

这个feature的意思就是说，我给你一个可以自定义前后预处理操作的模板，你参照模型自己实现去吧，实现好了编译生成lib文件，添加到tritonserver的backend里就行了。具体怎么把这个前后预处理程序和模型推理串在一起，这是下面即将要讲的tritonserver又一个feature，即model pipelines，模型流水线嘛，串在一起跑。

## **Model pipelines using Ensembling or Business Logic Scripting (BLS)**

triton inference server提供了两种方案用于搭建Model pipelines,第一种就是Ensembling Models，直译过来就是集合模型，就是把多个模型组成一个大的模型集合，这个集合中某些模型的输出作为某些模型的输出，当然，集合里还可能包含预处理/后处理等，反正就是一个计算集合体，下面给个图像分割+检测的例子，可以看到，送进来的是原始image，经过预处理后，预处理结果分别送到分类和分割网络。

![](figure/model_pipeline.png)

另外一个搭建Model pipelines的方案是BLS(Business Logic Scripting)，直译过来就是业务逻辑代码，有了Ensembling Models，为什么还要有BLS方案，Triton给出的解释是这样的，大概意思想表达就是有些业务逻辑比较复杂，不是简单的Model A结果给Model B再给Model C，可能还有循环、if-else判断等，这些在Ensembling Models里不太好搞定，所以干脆来个BLS方案吧:

> Triton's [ensemble](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md#ensemble-models) feature supports many use cases where multiple models are composed into a pipeline (or more generally a DAG, directed acyclic graph). However, there are many other use cases that are not supported because as part of the model pipeline they require loops, conditionals (if-then-else), data-dependent control-flow and other custom logic to be intermixed with model execution. We call this combination of custom logic and model executions **Business Logic Scripting (BLS)**.

## **HTTP/REST and GRPC inference protocols based on the community developed KServe protocol**

triton client可以使用HTTP或GRPC协议向triton inference server发送inference request，这两个协议都包含在KServe工具中。

那KServe又是啥？简单介绍一下，KServe（在0.7版本之前被命名为KFServing）是一个基于Kubernetes(k8s)的开源工具，提供自定义抽象（Kubernetes custom Resource Definition）来定义机器学习模型服务功能。它的主要重点是隐藏这种部署的潜在复杂性，这样用户只需要关注与ML相关的部分。它支持许多高级功能，如自动缩放、零缩放、金丝雀部署、自动请求批处理，以及许多流行的现成ML框架。它被彭博社、英伟达、三星SDS、思科等公司使用。

官册上还明确写到，除了HTTP和GRPC协议，clients还可以通过in-process C API与server通信，见:https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/customization_guide/inference_protocols.html#api-description

> Clients can communicate with Triton using either an [HTTP/REST protocol](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/customization_guide/inference_protocols.html#http-rest-and-grpc-protocols), a [GRPC protocol](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/customization_guide/inference_protocols.html#http-rest-and-grpc-protocols), or by an [in-process C API](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/customization_guide/inference_protocols.html#in-process-triton-server-api).

但是我仔细研究过这部分内容，好像不这是这么一回事，这个in-process C API更多地是为了backend和server通信的，而这个backend和server是同时运行在服务器上的，官网给的[simple.cc](https://github.com/triton-inference-server/server/blob/main/src/simple.cc)例子，可以研究一下。

## **A C API and Java API allow Triton to link directly into your application for edge and other in-process use cases**

我们编译Triton Inference Server项目时，会生成一个tritonserver可执行文件，以及一个libtritonserver.so动态库，这个tritonserver可执行文件就是通过调用这个动态库来提供server所有功能的。我们还可以在自己的程序里，包含tritonserver相关头文件，近而把triton inference server加入自己的程序中去，而Triton Inference Server provides就提供了一组兼容C的API，这些API定义在[tritonserver.h](https://github.com/triton-inference-server/core/blob/main/include/triton/core/tritonserver.h)中。同理，Java API。

## **Metrics indicating GPU utilization, server throughput, server latency, and more**

Triton提供了Prometheus metrics指标，用于监测GPU的运行状态，可通过访问http://localhost:8002/metrics获取，metric为纯文本格式 ，属于Nvidia DCGM部分了https://docs.nvidia.com/datacenter/dcgm/latest/index.html。

可以访问其官网近一步了解Metrics:https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html

通过curl命令，可以访问到server的Metrics数据:

```
$ curl localhost:8002/metrics
```

测试结果:

```
$ docker exec -it zd_0410 /bin/bash
[root@4bdff501308d apps]# cd /path/triton/
[root@4bdff501308d triton]# curl localhost:8002/metrics
# HELP nv_inference_request_success Number of successful inference requests, all batch sizes
# TYPE nv_inference_request_success counter
nv_inference_request_success{model="resnet50",version="1"} 0
nv_inference_request_success{model="clip",version="1"} 0
# HELP nv_inference_request_failure Number of failed inference requests, all batch sizes
# TYPE nv_inference_request_failure counter
nv_inference_request_failure{model="resnet50",version="1"} 0
nv_inference_request_failure{model="clip",version="1"} 0
# HELP nv_inference_count Number of inferences performed (does not include cached requests)
# TYPE nv_inference_count counter
nv_inference_count{model="resnet50",version="1"} 0
nv_inference_count{model="clip",version="1"} 0
# HELP nv_inference_exec_count Number of model executions performed (does not include cached requests)
# TYPE nv_inference_exec_count counter
nv_inference_exec_count{model="resnet50",version="1"} 0
nv_inference_exec_count{model="clip",version="1"} 0
# HELP nv_inference_request_duration_us Cumulative inference request duration in microseconds (includes cached requests)
# TYPE nv_inference_request_duration_us counter
nv_inference_request_duration_us{model="resnet50",version="1"} 0
nv_inference_request_duration_us{model="clip",version="1"} 0
# HELP nv_inference_queue_duration_us Cumulative inference queuing duration in microseconds (includes cached requests)
# TYPE nv_inference_queue_duration_us counter
nv_inference_queue_duration_us{model="resnet50",version="1"} 0
nv_inference_queue_duration_us{model="clip",version="1"} 0
# HELP nv_inference_compute_input_duration_us Cumulative compute input duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_input_duration_us counter
nv_inference_compute_input_duration_us{model="resnet50",version="1"} 0
nv_inference_compute_input_duration_us{model="clip",version="1"} 0
# HELP nv_inference_compute_infer_duration_us Cumulative compute inference duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_infer_duration_us counter
nv_inference_compute_infer_duration_us{model="resnet50",version="1"} 0
nv_inference_compute_infer_duration_us{model="clip",version="1"} 0
# HELP nv_inference_compute_output_duration_us Cumulative inference compute output duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_output_duration_us counter
nv_inference_compute_output_duration_us{model="resnet50",version="1"} 0
nv_inference_compute_output_duration_us{model="clip",version="1"} 0
# HELP nv_cache_num_hits_per_model Number of cache hits per model
# TYPE nv_cache_num_hits_per_model counter
nv_cache_num_hits_per_model{model="resnet50",version="1"} 0
nv_cache_num_hits_per_model{model="clip",version="1"} 0
# HELP nv_cache_hit_lookup_duration_per_model Total cache hit lookup duration per model, in microseconds
# TYPE nv_cache_hit_lookup_duration_per_model counter
nv_cache_hit_lookup_duration_per_model{model="resnet50",version="1"} 0
nv_cache_hit_lookup_duration_per_model{model="clip",version="1"} 0
# HELP nv_cache_num_misses_per_model Number of cache misses per model
# TYPE nv_cache_num_misses_per_model counter
nv_cache_num_misses_per_model{model="resnet50",version="1"} 0
nv_cache_num_misses_per_model{model="clip",version="1"} 0
# HELP nv_cache_miss_lookup_duration_per_model Total cache miss lookup duration per model, in microseconds
# TYPE nv_cache_miss_lookup_duration_per_model counter
nv_cache_miss_lookup_duration_per_model{model="resnet50",version="1"} 0
nv_cache_miss_lookup_duration_per_model{model="clip",version="1"} 0
# HELP nv_cache_miss_insertion_duration_per_model Total cache miss insertion duration per model, in microseconds
# TYPE nv_cache_miss_insertion_duration_per_model counter
nv_cache_miss_insertion_duration_per_model{model="resnet50",version="1"} 0
nv_cache_miss_insertion_duration_per_model{model="clip",version="1"} 0
```

