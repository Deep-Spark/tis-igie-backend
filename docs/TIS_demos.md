# Triton Inference Serverr功能演示(2023/05/08)

本文档当前所在的目录用于Triton Inference Server功能演示。

## Major Features

下表列出了Triton Inference Server各功能特性。

| Features                                                     | 是否支持 | 是否有例子 | 说明                                                         |
| ------------------------------------------------------------ | -------- | ---------- | ------------------------------------------------------------ |
| multiple deep learning frameworks                            | 支持     | 有         | 见下文demos章节                                              |
| Concurrent model execution                                   | 支持     | 有         | 支持多GPU及单GPU多stream的并发模型执行，见下文demos章节      |
| Dynamic batching                                             | 支持     | 有         | 见下文demos章节                                              |
| Provides Backend API that allows adding custom backends and pre/post processing operations | 支持     | 有         | 需要客户自己添加前后处理逻辑，见下文demos章节                |
| Model pipelines using Ensembling or Business Logic Scripting (BLS) | 支持     | 有         | 见下文demos章节                                              |
| HTTP/REST and GRPC inference protocols based on the community developed KServe protocol | 部分支持 | 有         | 目前支持HTTP协议                                             |
| A C API and Java API allow Triton to link directly into your application for edge and other ... | 支持     | 有         | 当前tritonserver支持该功能，当前igie backend里有使用到这些API。 |
| Metrics indicating GPU utilization, server throughput, server latency, and more | 支持     | 有         | 当前tritonserver支持该功能，属于GCGM功能范畴，见下文demos章节 |

## How to Use

### envs

虽然当前验证环境基于docker image，但由于无法覆盖到GPU Driver，因此这里简单说明下该container的软硬件环境。

**base docker image**

当前docker image是基于如下镜像制作出来的:

```
10.150.x.x/sw_test/apps:3.1.0.20230410.557-centos-7.8.2003-x86_64-10.2-python3.7_mr
```

**gpu driver**

请确认当前terminal下ixsmi命令有效，

```
[root@4bdff501308d triton]# ixsmi
Timestamp    Mon May  8 06:42:01 2023
+-----------------------------------------------------------------------------+
|  IX-ML: 3.1.0.2     Driver Version: 3.1.0       CUDA Version: 10.2          |
|-------------------------------+----------------------+----------------------|
| GPU  Name                     | Bus-Id               | Clock-SM  Clock-Mem  |
| Fan  Temp  Perf  Pwr:Usage/Cap|      Memory-Usage    | GPU-Util  Compute M. |
|===============================+======================+======================|
| 0    Iluvatar MR50            | 00000000:14:00.0     | 1000MHz   1600MHz    |
| 0%   33C   P0    18W / 75W    | 114MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
| 1    Iluvatar MR50            | 00000000:15:00.0     | 1000MHz   1600MHz    |
| 0%   31C   P0    19W / 75W    | 114MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
| 2    Iluvatar MR50            | 00000000:18:00.0     | 1000MHz   1600MHz    |
| 0%   33C   P0    19W / 75W    | 114MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
| 3    Iluvatar MR50            | 00000000:1D:00.0     | 1000MHz   1600MHz    |
| 0%   30C   P0    19W / 75W    | 114MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
...
```

当前docker image使用75W的MR GPU，后面demos涉及到多GPU模型并发推理，所以，请确保你的机器上至少有2块GPU。



### demos

以下章节通过一些例子，演示Triton Inference Server的基本使用，以及如何验证其各功能特性。

由于验证Triton Inference Server功能，需要server端和client端的配合，我们分别使用当前镜像，分别创建两个terminal，一个为server端，一个为client端，参考:

```
docker exec -it tritonserver /bin/bash
```



#### multiple deep learning frameworks

运行./run_server.sh脚本里的test_basic_model函数，启动server服务，运行./run_client.sh脚本里basic model里任意函数(比如run_resnet50)，测试TIS基本模型推理功能。

basic model里有4个模型例子，分别是resnet50，mobilenetv3,  shufflenet和clip，它们来自不同的deep learning框架，但经IGIE软件栈后，都被编译成igie可执行文件，供igie backend推理。

这里前3个例子区别不大，都是单输入/单输出的分类模型，而CLIP模型是一个多输入/多输出模型，设计这个demo，验证当前triton inference server的多输入/多输出模型支持能力。

下面例子是运行clip例子的结果。

server端:

```
I0508 08:50:03.489225 3060 igie.cc:209] model clip, instance clip_0, executing 1 requests
I0508 08:50:03.894729 3060 infer_response.cc:167] add response output: output: logits_per_text, type: FP32, shape: [1000,32]
I0508 08:50:03.894761 3060 http_server.cc:1118] HTTP using buffer for: 'logits_per_text', size: 128000, addr: 0x7f22e0ff07a0
I0508 08:50:03.894896 3060 infer_response.cc:167] add response output: output: logits_per_image, type: FP32, shape: [32,1000]
I0508 08:50:03.894908 3060 http_server.cc:1118] HTTP using buffer for: 'logits_per_image', size: 128000, addr: 0x7f22e0a9b700
I0508 08:50:03.894970 3060 http_server.cc:1192] HTTP release: size 128000, addr 0x7f22e0ff07a0
I0508 08:50:03.894980 3060 http_server.cc:1192] HTTP release: size 128000, addr 0x7f22e0a9b700
```

client端:

```
[root@4bdff501308d triton]# ./run_client.sh 
/usr/local/lib/python3.7/site-packages/tritonclientutils/__init__.py:34: DeprecationWarning: The package `tritonclientutils` is deprecated and will be removed in a future version. Please use instead `tritonclient.utils`
  "`tritonclient.utils`", DeprecationWarning)
 Testing on clip ...
# Part of desired result:
[30.5625   24.296875 19.65625  21.828125 18.53125  21.46875  20.203125
 16.46875  20.546875 15.953125 16.75     14.671875 16.375    19.921875
 14.171875 17.6875   16.625    19.0625   16.640625 16.984375]
Sending request to batching model ...
Client is infering
get result from clip, with version 1, total 2 outputs
# Part of actual result:
[30.5625   24.296875 19.65625  21.828125 18.53125  21.46875  20.203125
 16.46875  20.546875 15.953125 16.75     14.671875 16.375    19.921875
 14.171875 17.6875   16.625    19.0625   16.640625 16.984375]
# All close Asserting:
PASS!
[root@4bdff501308d triton]# 
```

#### Concurrent model execution

当前环境下triton inference server是支持并发模型执行的，并发模型执行，类型于CPU上的多线程，使得server能够同时处理多个client的request。

关于并发模型，以某一个模型为例，这里分两种情况，即单卡多模型和多卡多模型。

单卡多模型，即把同一个模型在同一个GPU上加载多份，比如把resnet50在GPU0上加载3份，形成3个modelinstance，它们可以同时推理(底层基于noblocking multi-stream机制)；

多卡多模型，即把一个模型在不同GPU上加载多份，比如把mobilenetv3在GPU0上加载2份，在GPU1上加载3份，一共形成5个modelinstance，可以实现最大5个模型并发推理能力。

这里仍然以resnet50模型为例，以下配置文件，将实现在将resnet50模型分别在GPU0上加载2个实例、在GPU1上加载两个实例:

```
name: "resnet50"
backend: "igie"
max_batch_size: 16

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
    count: 2
    kind: KIND_GPU
    gpus: [0]
  },
  {
    count: 2
    kind: KIND_GPU
    gpus: [1]
  }
]
```

运行./run_server.sh脚本里的test_dynamic_batching_model函数，即可启动server服务，这里我使用了当前机器的0号卡和2号卡:

```
export CUDA_VISIBLE_DEVICES=0,2
```

server端加载完模型的log如下:

```
I0509 11:01:48.656149 16095 backend_model_instance.cc:765] Starting backend thread for resnet50_0_0 at nice 0 on device 0...
I0509 11:01:48.656284 16095 igie.cc:154] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_1 (GPU device 0)
I0509 11:01:48.656310 16095 backend_model_instance.cc:110] Creating instance resnet50_0_1 on GPU 0 (7.1) 
...
I0509 11:01:48.708937 16095 backend_model_instance.cc:765] Starting backend thread for resnet50_0_1 at nice 0 on device 0...
I0509 11:01:48.709062 16095 igie.cc:154] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_0 (GPU device 1)
I0509 11:01:48.709084 16095 backend_model_instance.cc:110] Creating instance resnet50_1_0 on GPU 1 (7.1) 
...
I0509 11:01:48.743522 16095 backend_model_instance.cc:765] Starting backend thread for resnet50_1_0 at nice 0 on device 1...
I0509 11:01:48.743651 16095 igie.cc:154] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_1 (GPU device 1)
I0509 11:01:48.743672 16095 backend_model_instance.cc:110] Creating instance resnet50_1_1 on GPU 1 (7.1) 
...
I0509 11:01:48.770751 16095 backend_model_instance.cc:765] Starting backend thread for resnet50_1_1 at nice 0 on device 1...
I0509 11:01:48.770914 16095 model_lifecycle.cc:694] successfully loaded 'resnet50' version 1
```

可以看到，分别加载了4个实例:resnet50_0_0、resnet50_0_1、resnet50_1_0、resnet50_1_1。

在client端所在的terminal下，通过ixsmi，可以看到0号卡和2号卡上起的进程，以及GPU Memory使用量。

```
[root@4bdff501308d triton]# ixsmi
Timestamp    Tue May  9 11:04:29 2023
+-----------------------------------------------------------------------------+
|  IX-ML: 3.1.0.2     Driver Version: 3.1.0       CUDA Version: 10.2          |
|-------------------------------+----------------------+----------------------|
| GPU  Name                     | Bus-Id               | Clock-SM  Clock-Mem  |
| Fan  Temp  Perf  Pwr:Usage/Cap|      Memory-Usage    | GPU-Util  Compute M. |
|===============================+======================+======================|
| 0    Iluvatar MR50            | 00000000:14:00.0     | 1000MHz   1600MHz    |
| 0%   33C   P0    18W / 75W    | 626MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
| 1    Iluvatar MR50            | 00000000:15:00.0     | 1000MHz   1600MHz    |
| 0%   31C   P0    19W / 75W    | 114MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
| 2    Iluvatar MR50            | 00000000:18:00.0     | 1000MHz   1600MHz    |
| 0%   32C   P0    19W / 75W    | 626MiB / 16384MiB    | 0%        Default    |
+-------------------------------+----------------------+----------------------+
...

+-----------------------------------------------------------------------------+
| Processes:                                                       GPU Memory |
|  GPU        PID      Process name                                Usage(MiB) |
|=============================================================================|
|    0      16095      ./tritonserver --model-repository=/home...  512        |
|    2      16095      ./tritonserver --model-repository=/home...  512        |
+-----------------------------------------------------------------------------+
```

运行./run_client.sh脚本里run_concurrent_model函数，进行client的request动作，其中concurrent.py函数中，通过threading包创建多线程的方式向server发送推理请求，运行效果如下:

server端:

```
...
I0509 11:13:06.770540 40287 http_server.cc:3477] Started HTTPService at 0.0.0.0:8000
I0509 11:13:06.812379 40287 http_server.cc:184] Started Metrics Service at 0.0.0.0:8002
I0509 11:13:14.179928 40287 igie.cc:209] model resnet50, instance resnet50_0_0, executing 1 requests
I0509 11:13:14.242320 40287 igie.cc:209] model resnet50, instance resnet50_0_1, executing 1 requests
I0509 11:13:14.242638 40287 igie.cc:209] model resnet50, instance resnet50_1_0, executing 1 requests
I0509 11:13:14.242768 40287 igie.cc:209] model resnet50, instance resnet50_1_1, executing 1 requests
I0509 11:13:14.734399 40287 igie.cc:209] model resnet50, instance resnet50_0_0, executing 1 requests
I0509 11:13:14.734663 40287 igie.cc:209] model resnet50, instance resnet50_0_1, executing 1 requests
I0509 11:13:14.746341 40287 igie.cc:209] model resnet50, instance resnet50_0_0, executing 1 requests
I0509 11:13:14.755086 40287 igie.cc:209] model resnet50, instance resnet50_0_1, executing 1 requests
I0509 11:13:14.762586 40287 igie.cc:209] model resnet50, instance resnet50_0_0, executing 1 requests
I0509 11:13:14.771245 40287 igie.cc:209] model resnet50, instance resnet50_0_1, executing 1 requests
```

client端:

```
[root@4bdff501308d triton]# ./run_client.sh 
/usr/local/lib/python3.7/site-packages/tritonclientutils/__init__.py:34: DeprecationWarning: The package `tritonclientutils` is deprecated and will be removed in a future version. Please use instead `tritonclient.utils`
  "`tritonclient.utils`", DeprecationWarning)
client thread 0 run() ...
client thread 1 run() ...
client thread 2 run() ...
client thread 3 run() ...
client thread 4 run() ...
client thread 5 run() ...
client thread 7 run() ...
client thread 9 run() ...
client thread 8 run() ...
client thread 6 run() ...
client thread 1:get result from resnet50, with version 1, total 1 outputs
client thread 2:get result from resnet50, with version 1, total 1 outputs
client thread 3:get result from resnet50, with version 1, total 1 outputs
client thread 8:get result from resnet50, with version 1, total 1 outputs
client thread 5:get result from resnet50, with version 1, total 1 outputs
client thread 9:get result from resnet50, with version 1, total 1 outputs
client thread 7:get result from resnet50, with version 1, total 1 outputs
client thread 6:get result from resnet50, with version 1, total 1 outputs
client thread 0:get result from resnet50, with version 1, total 1 outputs
client thread 4:get result from resnet50, with version 1, total 1 outputs
All Passed.
```

#### Dynamic batching

运行./run_server.sh脚本里的test_concurrent_model函数，启动server服务，





运行./run_client.sh脚本里run_dynamic_batching_model函数，即可测试dynamic batching功能。

这里是把resnet50模型配置成最大支持16batch，在client中，开启两个并发的request，第一组分别发送5batch+6batch，由于之和小于16batch，所以server会把它们拼在一起组成一个11batch的数据，送给模型处理；第二组分别发送6batch+15batch，由于之和小于16batch，所以server只能分别处理它们。

**当执行case1时**:

server端(注意executing 2 requests，表示把两个batch合并来处理了):

```
...
I0509 09:06:20.933681 34071 igie.cc:209] model resnet50, instance resnet50_0, executing 2 requests
I0509 09:06:20.933763 34071 pinned_memory_manager.cc:161] pinned memory allocation: size 6623232, addr 0x7f7ca3ec4090
input expect 9633792 bytes, but received 6623232 bytes, which will padding zero in it.
I0509 09:06:21.365160 34071 infer_response.cc:167] add response output: output: output, type: FP32, shape: [5,1000]
I0509 09:06:21.365191 34071 http_server.cc:1118] HTTP using buffer for: 'output', size: 20000, addr: 0x7f7bb1ec9330
I0509 09:06:21.365207 34071 infer_response.cc:167] add response output: output: output, type: FP32, shape: [6,1000]
I0509 09:06:21.365214 34071 http_server.cc:1118] HTTP using buffer for: 'output', size: 24000, addr: 0x7f7bb1ed1340
...
```

client端:

```
 run case 1.
Sending request to batching model: input = [0.54851806 0.7639883  0.76938444 0.99466795 0.62724847] ...
Sending request to batching model: input = [0.77798563 0.77049464 0.6971642  0.10238528 0.5632942 ] ...
Response: {'model_name': 'resnet50', 'model_version': '1', 'outputs': [{'name': 'output', 'datatype': 'FP32', 'shape': [5, 1000], 'parameters': {'binary_data_size': 20000}}]}
OUTPUT = [0.00010901 0.00071783 0.00152783 0.00058559 0.00219708] ...
Response: {'model_name': 'resnet50', 'model_version': '1', 'outputs': [{'name': 'output', 'datatype': 'FP32', 'shape': [6, 1000], 'parameters': {'binary_data_size': 24000}}]}
OUTPUT = [0.00015911 0.00091291 0.00177176 0.00079548 0.00232212] ...
```

**当执行case2时:**

server端(注意其做了两次executing 1 requests，表示分别处理两个batch request的):

```
I0509 09:06:21.466459 34071 igie.cc:209] model resnet50, instance resnet50_0, executing 1 requests
input expect 9633792 bytes, but received 3612672 bytes, which will padding zero in it.
I0509 09:06:21.482282 34071 infer_response.cc:167] add response output: output: output, type: FP32, shape: [6,1000]
I0509 09:06:21.482320 34071 http_server.cc:1118] HTTP using buffer for: 'output', size: 24000, addr: 0x7f7bb1ec9330
I0509 09:06:21.482397 34071 http_server.cc:1192] HTTP release: size 24000, addr 0x7f7bb1ec9330
I0509 09:06:22.466532 34071 igie.cc:209] model resnet50, instance resnet50_0, executing 1 requests
input expect 9633792 bytes, but received 9031680 bytes, which will padding zero in it.
I0509 09:06:22.483920 34071 infer_response.cc:167] add response output: output: output, type: FP32, shape: [15,1000]
I0509 09:06:22.483973 34071 http_server.cc:1118] HTTP using buffer for: 'output', size: 60000, addr: 0x7f7bb1ec9330
I0509 09:06:22.484057 34071 http_server.cc:1192] HTTP release: size 60000, addr 0x7f7bb1ec9330
```

client端:

```
 run case 2.
Sending request to batching model: input = [0.68121094 0.16467914 0.391778   0.38946378 0.3894341 ] ...
Sending request to batching model: input = [0.6650861  0.77609307 0.79466397 0.77632153 0.17636444] ...
Response: {'model_name': 'resnet50', 'model_version': '1', 'outputs': [{'name': 'output', 'datatype': 'FP32', 'shape': [6, 1000], 'parameters': {'binary_data_size': 24000}}]}
OUTPUT = [0.00011456 0.00056858 0.00185975 0.00063865 0.00181489] ...
Response: {'model_name': 'resnet50', 'model_version': '1', 'outputs': [{'name': 'output', 'datatype': 'FP32', 'shape': [15, 1000], 'parameters': {'binary_data_size': 60000}}]}
OUTPUT = [0.00014051 0.00061635 0.00149672 0.00065803 0.00196932] ...
```

#### Provides Backend API that allows adding custom backends and pre/post processing operations

这里给出了一个对image进行preprocess的简单demo。

运行./run_server.sh脚本里的test_preprocess函数，启动server服务，运行./run_client.sh脚本里run_preprocess函数，即可测试该功用。该preprocess对一个(3, 224, 224)的图像进行UINT8到FP32的normalize操作。

运行./run_server.sh脚本里的test_preprocess函数，启动server服务，运行./run_client.sh脚本里run_preprocess，即可测试model pipeline功能。

server端:

```
I0509 06:04:59.827258 55018 preprocess.cc:502] model image_preprocess, instance image_preprocess_0, executing 1 requests
I0509 06:04:59.827328 55018 preprocess.cc:249] model image_preprocess: requests in batch 1
I0509 06:04:59.827382 55018 preprocess.cc:265] batched INPUT value: [ 34, 201, 72, 79, 158, 140, 146, 93, 215, 167, 209, 207, 221, 153, 168, 235, 98, 70, 26, 35 ]
tensor_size:150528
tensor_shape:
3 224 224 
I0509 06:04:59.827833 55018 infer_response.cc:167] add response output: output: OUTPUT, type: FP32, shape: [3,224,224]
I0509 06:04:59.827870 55018 http_server.cc:1118] HTTP using buffer for: 'OUTPUT', size: 602112, addr: 0x7f8e940a65f0
I0509 06:04:59.828132 55018 http_server.cc:1192] HTTP release: size 602112, addr 0x7f8e940a65f0
```

client端:

```
[root@4bdff501308d triton]# ./run_client.sh 
Sending request to batching model: input = [ 34 201  72  79 158 140 146  93 215 167] ...
Get response from server: output = [0.13333334 0.7882353  0.28235295 0.30980393 0.61960787 0.54901963
 0.57254905 0.3647059  0.84313726 0.654902  ] ...
```

#### Model pipelines using Ensembling or Business Logic Scripting (BLS)

triton inference server提供了两种方案用于搭建Model pipelines,第一种就是Ensembling Models，直译过来就是集合模型，就是把多个模型组成一个大的模型集合，这个集合中某些模型的输出作为某些模型的输出，当然，集合里还可能包含预处理/后处理等，反正就是一个计算集合体，下图是官网提供的图像分割+检测的例子，送进来的是原始image，经过预处理后，预处理结果分别送到分类和分割网络。

![](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/_images/ensemble_example0.png)

另外一个搭建Model pipelines的方案是BLS(Business Logic Scripting)，直译过来就是业务逻辑代码，有了Ensembling Models，为什么还要有BLS方案，Triton给出的解释是这样的，大概意思想表达就是有些业务逻辑比较复杂，不是简单的Model A结果给Model B再给Model C，可能还有循环、if-else判断等，这些在Ensembling Models里不太好搞定，所以干脆来个BLS方案吧:

> Triton's [ensemble](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md#ensemble-models) feature supports many use cases where multiple models are composed into a pipeline (or more generally a DAG, directed acyclic graph). However, there are many other use cases that are not supported because as part of the model pipeline they require loops, conditionals (if-then-else), data-dependent control-flow and other custom logic to be intermixed with model execution. We call this combination of custom logic and model executions **Business Logic Scripting (BLS)**.



当前环境下triton inference server提供了一个基于ensembling方案的model pipeline。

运行./run_server.sh脚本里的test_model_pipeline函数，启动server服务，运行./run_client.sh脚本里run_model_pipeline，即可测试model pipeline功能。

该例子演示一个preprocess + R50分类的完整功能，client端读取一个原始img.jpg，直接把原始int8数据丢给server，server端进行preprocess后，内部送给resnet50进行分类，分类结果返回client。

以下是运行结果:

server端:

```
[root@4bdff501308d triton]# ./run_server.sh 
I0508 10:37:40.887699 16508 pinned_memory_manager.cc:240] Pinned memory pool is created at '0x7f838cad1000' with size 268435456
I0508 10:37:40.887838 16508 cuda_memory_manager.cc:105] CUDA memory pool is created on device 0 with size 67108864
I0508 10:37:40.887846 16508 cuda_memory_manager.cc:105] CUDA memory pool is created on device 1 with size 67108864
I0508 10:37:40.908367 16508 model_config_utils.cc:646] Server side auto-completed config: name: "ensemble_resnet50"
platform: "ensemble"
max_batch_size: 1
...
```

client端:

```
[root@4bdff501308d triton]# ./run_client.sh 
[288]
Result is class: LEOPARD
```

可以看到，当前img.jpg被识别成LEOPARD美洲豹。

#### HTTP/REST and GRPC inference protocols based on the community developed KServe protocol

当前环境下triton inference server开启了HTTP和Metrics服务，暂未开启GRPC服务。triton client可以使用HTTP或GRPC协议向triton inference server发送inference request。

比如resnet50的client脚本，开头有import tritonclient.http。

```
# /path/triton/src/igie_backend/examples/clients/resnet50.py
...
import tritonclient.http as httpclient
...
```



#### A C API and Java API allow Triton to link directly into your application for edge and other in-process use cases

我们编译Triton Inference Server项目时，会生成一个tritonserver可执行文件，以及一个libtritonserver.so动态库，这个tritonserver可执行文件就是通过调用这个动态库来提供server所有功能的。

在tritonserver文件夹的bin和lib目录下，可以找到对应的文件

```
[root@4bdff501308d triton]# tree tritonserver/
tritonserver/
├── backends
│   ├── bls
│   │   └── libtriton_bls.so
│   ├── igie
│   │   └── libtriton_igie.so
│   ├── preprocess
│   │   └── libtriton_preprocess.so
│   └── python
│       ├── libtriton_python.so
│       ├── __pycache__
│       │   ├── triton_python_backend_utils.cpython-36.pyc
│       │   └── triton_python_backend_utils.cpython-37.pyc
│       ├── triton_python_backend_stub
│       └── triton_python_backend_utils.py
├── bin
│   └── tritonserver
└── lib
    └── libtritonserver.so

8 directories, 10 files
```

我们还可以在自己的程序里，包含tritonserver相关头文件，近而把triton inference server加入自己的程序中去，而Triton Inference Server provides就提供了一组兼容C的API，这些API定义在[tritonserver.h](https://github.com/triton-inference-server/core/blob/main/include/triton/core/tritonserver.h)中。同理，Java API。

#### Metrics indicating GPU utilization, server throughput, server latency, and more

Triton提供了Prometheus metrics指标，用于监测GPU的运行状态，可通过访问http://localhost:8002/metrics获取，metric为纯文本格式 ，属于Nvidia DCGM部分了https://docs.nvidia.com/datacenter/dcgm/latest/index.html。

可以访问其官网近一步了解Metrics:https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html

当前环境下triton inference server已经开启了metrics服务，同时，igie backend也添加了metrics统计信息，下面演示一下。

运行./run_server.sh脚本里的test_metrics函数，启动server服务，运行./run_client.sh脚本里run_metrics，进行client request请求，在server端terminal可以看到请求推理时间及模型计算时间的打印：

```
...
I0510 07:59:27.638209 73483 igie.cc:209] model resnet50, instance resnet50_0, executing 1 requests
I0510 07:59:28.069684 73483 infer_response.cc:167] add response output: output: output, type: FP32, shape: [16,1000]
I0510 07:59:28.069713 73483 http_server.cc:1118] HTTP using buffer for: 'output', size: 64000, addr: 0x7efb8df5d120
I0510 07:59:28.069778 73483 http_server.cc:1192] HTTP release: size 64000, addr 0x7efb8df5d120
I0510 07:59:28.069794 73483 igie_model_instance.cc:553] igie_inference_request_duration_us 431528
I0510 07:59:28.069800 73483 igie_model_instance.cc:556] igie_inference_compute_infer_duration_us 407512
```



另外，如果想看更多metrics信息，可通过curl命令，获取到server的Metrics数据，这里有更全的信息汇总。

```
$ curl localhost:8002/metrics
```

测试结果:

```
[root@4bdff501308d triton]# curl localhost:8002/metrics
# HELP nv_inference_request_success Number of successful inference requests, all batch sizes
# TYPE nv_inference_request_success counter
nv_inference_request_success{model="resnet50",version="1"} 1
# HELP nv_inference_request_failure Number of failed inference requests, all batch sizes
# TYPE nv_inference_request_failure counter
nv_inference_request_failure{model="resnet50",version="1"} 0
# HELP nv_inference_count Number of inferences performed (does not include cached requests)
# TYPE nv_inference_count counter
nv_inference_count{model="resnet50",version="1"} 16
# HELP nv_inference_exec_count Number of model executions performed (does not include cached requests)
# TYPE nv_inference_exec_count counter
nv_inference_exec_count{model="resnet50",version="1"} 1
# HELP nv_inference_request_duration_us Cumulative inference request duration in microseconds (includes cached requests)
# TYPE nv_inference_request_duration_us counter
nv_inference_request_duration_us{model="resnet50",version="1"} 431674
# HELP nv_inference_queue_duration_us Cumulative inference queuing duration in microseconds (includes cached requests)
# TYPE nv_inference_queue_duration_us counter
nv_inference_queue_duration_us{model="resnet50",version="1"} 143
# HELP nv_inference_compute_input_duration_us Cumulative compute input duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_input_duration_us counter
nv_inference_compute_input_duration_us{model="resnet50",version="1"} 23792
# HELP nv_inference_compute_infer_duration_us Cumulative compute inference duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_infer_duration_us counter
nv_inference_compute_infer_duration_us{model="resnet50",version="1"} 407512
# HELP nv_inference_compute_output_duration_us Cumulative inference compute output duration in microseconds (does not include cached requests)
# TYPE nv_inference_compute_output_duration_us counter
nv_inference_compute_output_duration_us{model="resnet50",version="1"} 224
# HELP nv_cache_num_hits_per_model Number of cache hits per model
# TYPE nv_cache_num_hits_per_model counter
nv_cache_num_hits_per_model{model="resnet50",version="1"} 0
# HELP nv_cache_hit_lookup_duration_per_model Total cache hit lookup duration per model, in microseconds
# TYPE nv_cache_hit_lookup_duration_per_model counter
nv_cache_hit_lookup_duration_per_model{model="resnet50",version="1"} 0
# HELP nv_cache_num_misses_per_model Number of cache misses per model
# TYPE nv_cache_num_misses_per_model counter
nv_cache_num_misses_per_model{model="resnet50",version="1"} 0
# HELP nv_cache_miss_lookup_duration_per_model Total cache miss lookup duration per model, in microseconds
# TYPE nv_cache_miss_lookup_duration_per_model counter
nv_cache_miss_lookup_duration_per_model{model="resnet50",version="1"} 0
# HELP nv_cache_miss_insertion_duration_per_model Total cache miss insertion duration per model, in microseconds
# TYPE nv_cache_miss_insertion_duration_per_model counter
nv_cache_miss_insertion_duration_per_model{model="resnet50",version="1"} 0
```

