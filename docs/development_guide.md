# Development Guide

如果你已经看过了TIS server里的相关docs，你会了解到TIS是一个功能强大的框架。就IGIE Backend而言，了解以下关于模型的概念，有助于你理解IGIE Backend工作流程。

上面说到，IGIE Backend相关概念与TIS对齐，从TIS Server层面，主要有Backend、Model、ModelInstance三个层级。
Backend即后端类型，在这里就是IGIE，Model在这里更侧重于模型的配置，而ModelInstance强调的是，当前Model创建了多少个实例，这些实例共享Model里共有资源，每个实例可以执行不同的推理。

## TIS模型配置文件

为了更清楚地说明上面三个概念，下面举一个ResNet50的例子。

每个模型在部署时，都要编写一个config.pbtxt的配置文件，里面描述了模型相关细节，配置也比较简单，你一看就懂的，下面是ResNet50模型的config.pbtxt文件:

```
name: "mobilenet_v3"
backend: "igie"
max_batch_size: 32

input [
  {
    name: "images"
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
    kind: KIND_CPU
  }
]
```

有了config.pbtxt后，TIS server在启动时，扫描模型时，会读取这个配置文件，以及同级目录下的模型文件，最终生成如下JSON格式配置文件，它将作用于server整个工作期间，上面说到的Model以及ModelInstance在工作时，都以此配置文件为参考。

```
{"name":"resnet50","platform":"","backend":"igie","version_policy":{"latest":{"num_versions":1}},"max_batch_size":16,"input":[{"name":"input","data_type":"TYPE_FP32","format":"FORMAT_NONE","dims":[3,224,224],"is_shape_tensor":false,"allow_ragged_batch":false,"optional":false}],"output":[{"name":"output","data_type":"TYPE_FP32","dims":[1000],"label_filename":"","is_shape_tensor":false}],"batch_input":[],"batch_output":[],"optimization":{"priority":"PRIORITY_DEFAULT","input_pinned_memory":{"enable":true},"output_pinned_memory":{"enable":true},"gather_kernel_buffer_threshold":0,"eager_batching":false},"instance_group":[{"name":"resnet50_0","kind":"KIND_CPU","count":1,"gpus":[],"secondary_devices":[],"profile":[],"passive":false,"host_policy":""}],"default_model_filename":"","cc_model_filenames":{},"metric_tags":{},"parameters":{},"model_warmup":[]}
```

这里，name="resnet50"，表示当前的Model配置是针对resnet50这个模型的，backend选择的是igie，同时里面有最大batch size，模型输入/输出详细描述。

同时，该配置文件里还有个instance_group项，这里有个resnet50_0的instance，也就是说，拿当前模型创建了一个resnet50_0的实例。在resnet50_0里，有推理后端类型(CPU or GPU)，如果用gpus，用了哪几块，以及推理模型文件在哪，模型有没有预热等信息。

## TIS IGIE Backend接口函数

TIS IGIE Backend的接口设计下是遵守以上层次概念。

在igie.cc中，主要对接TIS Backend API，它们是:

```
// backend relevant
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_Initialize(TRITONBACKEND_Backend* backend);
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_Finalize(TRITONBACKEND_Backend* backend);

// backend model relevant
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInitialize(TRITONBACKEND_Model* model);
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelFinalize(TRITONBACKEND_Model* model);

// backend model instance relevant
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceInitialize(TRITONBACKEND_ModelInstance* instance);
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceFinalize(TRITONBACKEND_ModelInstance* instance);
// the key-point of IGIE Backend.
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceExecute();
```

上面讲了，从backend到model再到modelinstance，每个层级都有初始化和完成函数，其中在ModelInstance中有个Execute()函数，该函数用来处理来自client的数据请求的，IGIE模型推理也是在该函数里完成的。

## TIS IGIE Backend用到的类

### ModelState类

在TIS IGIE Backend中，在model和modelinstance里定义了两个大类。

其中在model中，定义了ModelState类，它继承BackendModel类，在ModelState里有个静态Create()函数，在Create()函数里，完成了模型相关创建工作，这里主要是调用tritonbackend.h里的公共函数，生成JSON形式的模型配置文件，主要涉及模型名称、平台、模型输入/输出、模型版本等。

### ModelInstanceState类

ModelInstanceState类中同样有静态Create()函数，在Create()函数中，根据ModelState提供的JSON文件，近一步完善配置文件的instance_group项信息，加载指定路径下的模型文件。同时，在ModelInstanceState里还实现了ProcessRequests()函数，该函数负责处理client的推理请求。

ModelInstanceState类的实现是整个TIS IGIE Backend的核心，这里详细讲解一下。

#### ModelInstanceState类成员变量

由于最终是调用IGIE C/C++接口进行推理，所以在ModelInstanceState类内部有IGIE模型、接口函数句柄以及输入/输出，它们是:

```
class ModelInstanceState : public BackendModelInstance {
  ...
 private:
  // IGIE inference device.
  DLDevice device_{kDLILUVATAR, 0};
  // model APIs
  tvm::runtime::Module _gmod;
  tvm::runtime::PackedFunc _set_input;
  tvm::runtime::PackedFunc _get_output;
  tvm::runtime::PackedFunc _run;

  // io
  std::unordered_map<std::string, tvm::runtime::NDArray > inputs;
  std::unordered_map<std::string, tvm::runtime::NDArray > outputs;

};
```

_gmod用来加载编译后的igie模型*.so文件，同时获取模型输入输出及推理函数接口(_set_input/_get_output/_run)，由于IGIE推理前后要与TIS server架构交互，对接数据流，所以这里又定义了inputs和outputs，你可以把它们理解成缓存buffer，考虑到模型的输入/输出可能不止一个，所以这里使用unorder_map来描述，以{输入/输出名:buffer}键值对的形式存储，比如Resnet50的输入为{“input": NDArray[32, 3, 224, 224]}。

#### ModelInstanceState类成员函数

ModelInstanceState里主要的两个函数:Create()和ProcessRequests()。

**Create()**

Create()函数用来创建ModelInstance实例，TIS server在启动时，每个模型都会调用一次Create()函数。

Create()函数的逻辑主要是两步，先创建一个ModelInstance实例，再调用该实例的LoadModule()接口，加载IGIE模型文件，初始化IO等，Create()函数核心代码如下:

```
TRITONSERVER_Error*
ModelInstanceState::Create(
    ModelState* model_state, TRITONBACKEND_ModelInstance* triton_model_instance,
    ModelInstanceState** state)
{
  try {
    *state = new ModelInstanceState(model_state, triton_model_instance);
  }
  ...

  (*state)->LoadModule(model_path);
  ...
}
```

LoadModule()函数的逻辑如下:

```
void ModelInstanceState::LoadModule(const std::string& file_name) {
  tvm::runtime::Module mod_factory = tvm::runtime::Module::LoadFromFile(file_name);
  _gmod = mod_factory.GetFunction("default")(device_);
  _set_input = _gmod.GetFunction("set_input");
  _get_output = _gmod.GetFunction("get_output");
  _run = _gmod.GetFunction("run");

  InitIOTensor("input");
  InitIOTensor("output");
}
```

**ProcessRequests()**

ProcessRequests()函数里完成客户推理请求，自然能想到其部分大致可以分为3步:准备输入数据、模型推理、获取推理结果并返回。

ProcessRequests()函数的核心代码下如:

```
void ModelInstanceState::ProcessRequests(
    TRITONBACKEND_Request** requests, const uint32_t request_count) 
{
    ...
    _set_input(req_input_name, input_placeholder);

    _run();
    
    _get_output(0, output_placeholder);
    ...
    
    responder.ProcessTensor(
      "output", TRITONSERVER_TYPE_FP32, output_batch_shape, output_buffer,
      output_buffer_memory_type, output_buffer_memory_type_id);
    ...
}
```

最后要说的是，这个ProcessRequests()是在igie.cc里被TRITONBACKEND_ModelInstanceExecute()函数调用，后者是对接TIS server的标准接口，调用关系如下:

```
TRITONBACKEND_ISPEC TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceExecute(
    TRITONBACKEND_ModelInstance* instance, TRITONBACKEND_Request** requests,
    const uint32_t request_count)
{
  ModelInstanceState* instance_state;
  RETURN_IF_ERROR(TRITONBACKEND_ModelInstanceState(
      instance, reinterpret_cast<void**>(&instance_state)));
  ModelState* model_state = instance_state->StateForModel();
 
  ...
  
  instance_state->ProcessRequests(requests, request_count);

  return nullptr;  // success
}
```



## TIS工作流程

在examples/clients里，是例子模型的客户端请求demo, examples/model_repos目录时是对应的各模型示例，你可以运行各自的shell脚本生成编译后的文件，这些文件需要打包到TIS server能访问的特定目录，供服务器在响应客户请求时，加载模型并执行推理任务。

以mobilenet_v3模型为例，客户端运行mobilenetv3.py脚本，调用httpclient.InferenceServerClient().infer()接口，即可对server端发送推理请求，核心代码为:

```
model_name = "mobilenet_v3"
inputs = [ httpclient.InferInput(input_name, shape, "FP32")]
inputs[0].set_data_from_numpy(input_data)

response = triton_client.infer(model_name, inputs)

result_meta = response.get_response()
```

server端会根据client端的模型名称，调用对应的modelinstance实例进行模型推理，这里model_name = "mobilenet_v3"，所以会调用先前初始化的mobilenet_v3模型实例来处来client的请求，核心代码们于igie.cc约199行:

```
TRITONBACKEND_ISPEC TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceExecute(
    TRITONBACKEND_ModelInstance* instance, TRITONBACKEND_Request** requests,
    const uint32_t request_count)
{
  ...
  instance_state->ProcessRequests(requests, request_count);

  return nullptr;  // success
}
```

这个instance_state在Create()时，加载了mobilenet_v3的so文件，所以ProcessRequests()函数中推理结果也是针对mobilenet_v3的，从而实现不同模型推理请求，执行不同的推理任务。



## 多输入多输出模型的支持

有些模型是多输入多输出的，TIS IGIE Backend也是支持的，只需要在配置文件里设定好即可，下面举个CLIP模型的例子。

CLIP的模型输入有三个:

```
input [
  {
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [1000, 22]
  },
  {
    name: "pixel_values"
    data_type: TYPE_FP32
    dims: [32, 3, 224, 224]
  },
  {
    name: "attention_mask"
    data_type: TYPE_INT64
    dims: [1000, 22]
  }
]
```

模型有8个输出，但IGIE-ModelZoo里只用了logits_per_image结果来验证topk。这里主要验证TIS IGIE Backend的多输入多输出功能，下面添加4个输出为例:

```
output [
  {
    name: "logits_per_image"
    data_type: TYPE_FP32
    dims: [32, 1000]
  },
  {
    name: "logits_per_text"
    data_type: TYPE_FP32
    dims: [1000, 32]
  },
  {
    name: "text_embeds"
    data_type: TYPE_FP32
    dims: [1000, 512]
  },
  {
    name: "image_embeds"
    data_type: TYPE_FP32
    dims: [32, 512]
  }
]
```

## What's More?

To be continue..