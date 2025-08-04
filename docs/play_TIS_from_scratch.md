[TOC]

本文介绍如何从零开始搭建一个Triton Inference Server(以下简称TIS)环境(使用天数MR50显卡做模型推理)。

！注:此前文档是基于研发内部daily-build包做tis的server和backend编译的，当前软件栈已经更新的3.2.0，在3.2.0-sdk中又出现了一些新的编译问题，在此更新下文档。

# TIS介绍

Triton Inference Server是一个用于推理（inference）的开源软件平台，它支持多种深度学习框架（如TensorFlow、PyTorch、ONNX等），可以在GPU和CPU等加速器上进行高效的数据推理，支持多种推理协议（如gRPC、HTTP等），同时还提供了灵活的部署选项，可以轻松地在本地计算机、数据中心或云端环境中使用。

Triton Inference Server是一个高度可扩展的解决方案，支持多种推理工作负载，包括图像分类、目标检测、语音识别等，以及针对NLP任务的自然语言处理（NLP）库。它还提供了灵活的配置选项，使用户可以根据需要定制推理性能和准确性。

使用Triton Inference Server，您可以无需重新训练模型或使用专有硬件，轻松且高效的进行模型部署和推理，从而加速模型的开发和部署。同时，它对于大规模机器学习部署的管理，提供了方便的接口和交互式管理控制台，包括生命周期、部署版本管理、监控等功能，为AI的产业化应用提供了重要的支持。

综上，Triton Inference Server提供了一个灵活、高效、可扩展和易于使用的推理平台，是深度学习模型在生产环境中部署的重要工具之一。

# 开箱测试

## 启动tritonserver

你可以基于已经发布的docker image快速验证，先拉取镜像:

```
docker pull 10.150.x.x:80/performance/tritonserver-corex-3.2.0-centos7.8:20230817
```

创建容器:

```
docker run -it --name tritonserver --privileged --cap-add=ALL --pid=host --ipc=host -v /dev:/dev -v /lib/modules:/lib/modules -v /usr/src:/usr/src -v /home:/home -v /data:/data -v /mnt/nas:/mnt/nas 10.150.x.x:80/performance/tritonserver-corex-3.2.0-centos7.8:20230817  /bin/bash
```

进入容器后，TIS相关内容位于/opt/apps/triton，进入该目录，运行./run_server.sh启动tritonserver服务，启动效果如下:

```
[root@4bdff501308d triton]# ./run_server.sh 
I0412 07:54:16.711712 44398 pinned_memory_manager.cc:240] Pinned memory pool is created at '0x7f4887233000' with size 268435456
I0412 07:54:16.711852 44398 cuda_memory_manager.cc:105] CUDA memory pool is created on device 0 with size 67108864
I0412 07:54:16.716049 44398 model_lifecycle.cc:459] loading: clip:1
I0412 07:54:16.716079 44398 model_lifecycle.cc:459] loading: mobilenet_v3:1
I0412 07:54:16.716096 44398 model_lifecycle.cc:459] loading: resnet50:1
I0412 07:54:16.716123 44398 model_lifecycle.cc:459] loading: shufflenet:1
I0412 07:54:17.009869 44398 igie.cc:48] TRITONBACKEND_Initialize: igie
...
I0412 07:54:17.412054 44398 server.cc:633] 
+--------------+---------+--------+
| Model        | Version | Status |
+--------------+---------+--------+
| clip         | 1       | READY  |
| mobilenet_v3 | 1       | READY  |
| resnet50     | 1       | READY  |
| shufflenet   | 1       | READY  |
+--------------+---------+--------+
...
I0412 07:54:17.416443 44398 grpc_server.cc:4819] Started GRPCInferenceService at 0.0.0.0:8001
I0412 07:54:17.417301 44398 http_server.cc:3477] Started HTTPService at 0.0.0.0:8000
I0412 07:54:17.458519 44398 http_server.cc:184] Started Metrics Service at 0.0.0.0:8002
```

## 测试tritonclient

上面创建的docker容器，另起一个terminal：

```
docker exec -it  tritonserver  /bin/bash
```

同样地，进入/opt/apps/triton/tests目录，在tests下有大量测试脚本，比如运行一个resnet50的例子，启动test_resnet50.sh后，client端会先在本地推理一份作为正确性参考，然后向server发送推理请求，server推理结束并返回结果，最终，client会对两个结果做对比，验证server推理的正确性。

测试效果如下:

```
[root@4bdff501308d tests]# ./test_resnet50.sh 
/usr/local/lib/python3.7/site-packages/tritonclientutils/__init__.py:34: DeprecationWarning: The package `tritonclientutils` is deprecated and will be removed in a future version. Please use instead `tritonclient.utils`
  "`tritonclient.utils`", DeprecationWarning)
# Part of desired result:
[1.1914477e-01 5.0131883e-05 3.7626064e-04 3.6611164e-04 3.0470517e-04
 1.5289359e-05 3.9657582e-05 2.1671100e-07 2.7589488e-07 1.5932524e-07
 6.6904875e-08 1.8266726e-07 1.2176024e-06 5.3180122e-07 1.0404539e-06
 5.8778869e-07 3.8046867e-08 1.5168112e-06 1.1259300e-07 1.5716178e-07]
Sending request to batching model ...
Client is infering
get result from resnet50, with version 1, total 1 outputs
# Part of actual result:
[1.1914477e-01 5.0131883e-05 3.7626064e-04 3.6611164e-04 3.0470517e-04
 1.5289359e-05 3.9657582e-05 2.1671100e-07 2.7589488e-07 1.5932524e-07
 6.6904875e-08 1.8266726e-07 1.2176024e-06 5.3180122e-07 1.0404539e-06
 5.8778869e-07 3.8046867e-08 1.5168112e-06 1.1259300e-07 1.5716178e-07]
# All close Asserting:
PASS!
```

# 相关仓库

TIS早期是将源码全部放在server仓库里的 ，随着项目越来越大，拆分出server、core、common、backend等。

TIS所有仓库见https://github.com/orgs/triton-inference-server/repositories


## TIS目录结构

TIS作为一种基础服务，放在/opt/triton目录下。在triton目录结构如下:

```
[root@c31f39e86e14 /]# tree -L 4 /opt/triton/
/opt/triton/
├── build_backend.sh
├── build_server.sh
├── datasets
│   ├── imagenet
│   │   └── val
│   │       └── n01440764
│   └── init_data.sh
├── deploy.sh
├── init_envs.sh
├── models
│   ├── basic
│   │   ├── clip
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   ├── mobilenet_v3
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   ├── resnet50
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   └── shufflenet
│   │       ├── 1
│   │       └── config.pbtxt
│   ├── concurrent
│   │   └── resnet50
│   │       ├── 1
│   │       └── config.pbtxt
│   ├── dynamic_batching
│   │   └── resnet50
│   │       ├── 1
│   │       └── config.pbtxt
│   ├── metrics
│   │   └── resnet50
│   │       ├── 1
│   │       └── config.pbtxt
│   ├── model_pipeline
│   │   ├── ensemble_resnet50
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   ├── img2.jpg
│   │   ├── img.jpg
│   │   ├── preprocess
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   └── resnet50
│   │       ├── 1
│   │       ├── config.pbtxt
│   │       └── labels.txt
│   ├── nlp
│   │   ├── bart
│   │   │   ├── 1
│   │   │   └── config.pbtxt
│   │   └── bert
│   │       ├── 1
│   │       └── config.pbtxt
│   └── preprocess
│       └── image_preprocess
│           ├── 1
│           └── config.pbtxt
├── README.md
├── run_client.sh
├── run_server.sh
├── stop_server
└── tritonserver
    ├── backends
    │   ├── bls
    │   │   └── libtriton_bls.so
    │   ├── build
    │   ├── igie
    │   │   └── libtriton_igie.so
    │   ├── preprocess
    │   │   └── libtriton_preprocess.so
    │   ├── python
    │   │   ├── libtriton_python.so
    │   │   ├── __pycache__
    │   │   ├── triton_python_backend_stub
    │   │   └── triton_python_backend_utils.py
    │   └── recommended
    │       └── libtriton_recommended.so
    ├── bin
    │   └── tritonserver
    └── lib
        └── libtritonserver.so

49 directories, 34 files
```

下面详细说明一下如何手拉手一起制作这个tis镜像。

# 搭建编译环境

我们是在TIS整个架构的基础上，开发了适配公司显卡的backend，底层使用IGIE软件栈(C/C++接口)，同时为了快速交流方便，快速验证，这里是基于docker搭建的TIS运行环境。

## 安装cuda toolkit

参考：2.5.1章节 [软件栈安装指南 ](http://10.150.9.95/docs/4-sdk-docs-mr-x86-zh/_source/installation.html#id8)

安装cuda-10.2时，需要使用静默安装方式，添加路径才行，不然会报错:[深度学习环境配置 ubuntu安装CUDA10.2失败！_IT技术分享网 (5ityx.com)](http://www.5ityx.com/cate100/368707.html)

```
wget http://sw.iluvatar.ai/download/infra/nvidia/cuda/10.2/cuda_10.2.89_440.33.01_linux.run

# sudo sh cuda_10.2.89_440.33.01_linux.run

# 静默安装方式并添加路径
sudo bash ./cuda_10.2.89_440.33.01_linux.run --silent --toolkit --samples --librarypath=/usr/local/cuda
```

安装好后的效果:

```
@s-113-x-x:~/data/sdk$ ls /usr/local/cuda
bin  EULA.txt  include  libnsight  nsight-compute-2019.5.0  nsight-systems-2019.5.2  nvvm   samples  src      tools
doc  extras    lib64    libnvvp    nsightee_plugins         nvml                     nvvmx  share    targets  version.txt
```

## 安装sdk

拉取centos发布run包，使用静默安装方式，以3.2.0为例, docker-installer默认是自带toolkit的，会放在镜像的/usr/local/corex-VERSION下面，所以不用加--toolkit

```
wget http://10.113.x.x/corex/release_packages/3.2.0-MR/x86/corex-docker-installer-3.2.0-10.2-centos7.8.2003-py3.7-x86_64.run

sudo bash corex-docker-installer-3.2.0-10.2-centos7.8.2003-py3.7-x86_64.run --silent --driver --disable-dkms
```

安装过程

```
$ sudo bash corex-docker-installer-3.2.0-10.2-centos7.8.2003-py3.7-x86_64.run --silent --driver --disable-dkms
Verifying archive integrity...  100%   All good.
Uncompressing Corex Centos Docker Installer  100%  
Silent installation.

Start to install the Corex Driver.

Start to build image corex:3.2.0

It may take some minutes to build image, please wait...

Driver:        Installed
For the Corex Driver uninstallation, please run command:
    sudo /usr/local/corex-3.2.0/bin/corex-driver-uninstaller
Logfile is /var/log/iluvatarcorex/driver_installer.log


Docker image corex:3.2.0 is ready, load corex container as following example:
    docker run -it -v /usr/src:/usr/src -v /lib/modules:/lib/modules -v /dev:/dev \
        --privileged --cap-add=ALL --pid=host corex:3.2.0
Logfile is /var/log/iluvatarcorex/docker_installer.log
```

检查docker image

```
$ sudo docker images -a 
REPOSITORY                    TAG                                                           IMAGE ID       CREATED              SIZE
corex                         3.2.0                                                         60c7801569cc   About a minute ago   14.2GB
```

## 启动容器

比如，你可以用上面镜像创建如下容器:

```
sudo docker run -it --name tis_3.2.0 --shm-size="32g" --privileged --pid=host --ipc=host --cap-add=ALL -v /dev:/dev -v /lib/modules:/lib/modules -v /usr/src:/usr/src -v /home:/home -v /data:/data -v /mnt/nas:/mnt/nas corex:3.2.0  /bin/bash
```

# 编译server

## 安装编译依赖

简单来说，TIS在ubuntu环境下是相对好编译的，但我们日常IGIE开发包，更多是使用centos系统，centos系统下编译triton server就比较复杂了，因为triton server的很编译依赖在centos系统中都是没有的，有些动态库无法像ubuntu那样直接apt install安装，只能找到依赖库源码，从源码编译并配置，所以相对较繁琐些，请耐心往下看。

以下编译依赖，是我在centos下编译triton server时遇到的报错，并进行解决的记录。中间过程就不谈了，但只要严格按照以下步骤把它们安装好，triton server是可以正常编译的。

### openssl

参考:https://github.com/libevent/libevent/issues/745

在centos中，编译时，会出现找不到openssl头文件的情况:

```
./.libs/libevent_openssl.so: undefined reference to `BIO_meth_set_read'
./.libs/libevent_openssl.so: undefined reference to `BIO_set_shutdown'
./.libs/libevent_openssl.so: undefined reference to `BIO_get_data'
./.libs/libevent_openssl.so: undefined reference to `BIO_meth_set_write'
...
```

这时，需要用下面命令配置一下:

export PKG_CONFIG_PATH=$PKG_CONFIG_PATH:/usr/local/lib64/pkgconfig/

### rapidjson

报错:找不到RapidJson

```
git clone https://github.com/Tencent/rapidjson.git
cd rapidjson
mkdir build
cd build
cmake ..
make 
make install
```

### c-ares

编译时会报错:Could NOT find c-ares (missing: c-ares_DIR)，需要从github上clone c-ares并安装一下:

```
git clone https://github.com/c-ares/c-ares.git
cd c-ares
mkdir build
cd build
cmake ..
make && make install
```

### re2

centos下无法直接yum install re2，只能源码安装:

```
git clone https://github.com/google/re2.git
cd re2
mkdir build
cd build
cmake ..
make && make install
```

注意，这个make install后，libcares*.so默认是安装到/usr/local/lib64/下面了，我们还需要copy一份到usr/lib64/目录中，不然后面运行tritonserver时会报错找不到libcares:

./tritonserver: error while loading shared libraries: libcares.so.2: cannot open shared object file: No such file or directory

别问我怎么知道的，copy就是喽:

```
cp /usr/local/lib64/libcare* /usr/lib64/
```

确认copy成功:

```
[root@4bdff501308d bin]# ls /usr/lib64 | grep libcare*
libcares.so
libcares.so.2
libcares.so.2.6.0
```

### **absl**

依然源码安装，注意，triton inference server使用的是指定版本的absl，要切到指定版本编译并安装，不然server编译不过。

```
git clone https://github.com/abseil/abseil-cpp.git
cd abseil-cpp/
git checkout 20220623.0
mkdir build
cd build
cmake ..
make && make install
```

### b64

fatal error: b64/cdecode.h

libb64库不是 CentOS 系统上的标准库，需要自行安装，项目地址:https://libb64.sourceforge.net/

```
wget https://sourceforge.net/projects/libb64/files/libb64/libb64/libb64-1.2.src.zip
unzip libb64-1.2.src.zip
cd libb64-1.2
```

下载该源码后，其official文档介绍，其只能编译生成静态库，不支持make install，这时，我们需要自己将其编译成libb64.so的动态库形式，下面配置CMakeLists.txt:

```
 cmake_minimum_required(VERSION 3.5)
project(b64 VERSION 1.0.0)

# add header files
include_directories(include/b64)
# add c files
add_library(${PROJECT_NAME} SHARED src/cdecode.c src/cencode.c)

# set lib version
set_target_properties(${PROJECT_NAME} PROPERTIES VERSION ${PROJECT_VERSION})

# set lib name
set_target_properties(${PROJECT_NAME} PROPERTIES OUTPUT_NAME "b64")
```

然后就是编译，生成lib

```
mkdir build
cd build
cmake ..
make 
```

在build目录生成libb64.so和libb64.so.1.0.0，将它们copy到/usr/lib64目录下。

```
cp -R /path/libb64-1.2/build/libb64.so* /usr/lib64/
```

同时，将该库下include下的b64目录整个copy到/usr/include目录下。

直接将头文件copy到/usr/include

```
cp -R /path/libb64-1.2/include/b64 /usr/include/
```

### boost

!! 注意，虽然当前docker镜像里有boost库，但其版本太老了(v1.53)，通过下面命令查看boost版本:

```
[root@4bdff501308d boost]# cat /usr/include/boost/version.hpp
...
#define BOOST_LIB_VERSION "1_53"
...
```

编译server时会报错，一些头文件都找不到，比如：

```
/path/triton/src/server/src/triton_signal.cc:38:10: fatal error: boost/stacktrace.hpp: No such file or directory
 #include <boost/stacktrace.hpp>
          ^~~~~~~~~~~~~~~~~~~~~~
compilation terminated.
```

解决办法是，安装较新的boost版本，下面内容介绍如何安装1.81版本的boost。

boost是一个有名的、流行的C++开发库。boost的源代码托管在GitHub上:https://github.com/boostorg/boost.git

运行./bootstrap.sh，会在当前目录下生成./b2程序，使用该程序来生成头文件和动态库。

下面程序，通过指定--includedir为build，运行./b2后，会在build目录下生成boost文件夹及lib文件夹，前者是boost所有的头文件，后者是各种动态链接库。

```
wget https://boostorg.jfrog.io/artifactory/main/release/1.81.0/source/boost_1_81_0.tar.bz2
tar --bzip2 -xf boost_1_81_0.tar.bz2
cd boost_1_81_0
sh ./bootstrap.sh
./b2 install --includedir=build
```

我们需要分别生成的头文件和动态库copy到usr目录，在copy前，先把老的boost备份一下:

```
# backup boost
cd /usr/include
mv boost boost_bkp
cd /usr/lib64
mkdir libboost_bkp
mv libboost* ./libboost_bkp

# install boost 1.81 version manually.
cd /path/boost_1_81_0/build
cp -R boost /usr/include/  # copy头文件
cd boost_1_81_0/build/lib 
cp * /usr/lib64/
```

### **dcgm**

找不到libdcgm.so.

```
wget http://10.150.x.x/infra/dcgm/dcgm-dev-amd64.run
bash dcgm-dev-amd64.run
```

### **numa**

找不到numa.h

```
# 直接yum安装
yum install numactl-devel

# 源码安装没编过
git clone https://github.com/numactl/numactl.git
cd numactl
./autogen.sh
./configure
make 
make install
```



## 编译过程

先把server的源码下载下来，使用:

```
git clone https://github.com/triton-inference-server/server.git
```

进入tis-server目录，./build.sh脚本用于tritonserver的编译，该脚本配置如下:

```
./build.py  -v \
            --no-container-build \
            --build-dir=`pwd`/build_mr \
            --enable-logging \
            --enable-stats \
            --enable-tracing \
            --enable-metrics \
            --enable-gpu-metrics \
            --enable-gpu \
            --repo-tag=common:r22.12 \
            --repo-tag=core:r22.12 \
            --repo-tag=backend:r22.12 \
            --repo-tag=thirdparty:r22.12 \
            --backend=python:r22.12 \
            --build-parallel=64 \
            --endpoint=http  \
            --enable-ensemble 
```

虽然我们是在docker下编译tritonserver，但我们依然选择非docker方式，对于tritonserver来说，当前docker就是它的host，编译依赖已经在前面安装好了。--repo-tag分别指定所使用的其它库及版本。在server仓库的readme里，有详细的介绍build.py各参数含义，不清楚的地方，可以再次查阅[build.md](https://github.com/triton-inference-server/server/blob/main/docs/customization_guide/build.md)。

运行./build.sh脚本，编译过程比较长，中间会多次拉取公司内部bitbucket及github上项目源码。你可以将编译过程存成日志，方便查看，比如:

```
./build.sh > build.log
```

!注意:编译最后，会提示Install这步报错:

```
+ mkdir -p /path/triton/src/server/build_mr/opt/tritonserver/bin
+ cp /path/triton/src/server/build_mr/tritonserver/install/bin/tritonserver /path/triton/src/server/build_mr/opt/tritonserver/bin
+ mkdir -p /path/triton/src/server/build_mr/opt/tritonserver/lib
+ cp /path/triton/src/server/build_mr/tritonserver/install/lib/libtritonserver.so /path/triton/src/server/build_mr/opt/tritonserver/lib
cp: cannot stat ‘/path/triton/src/server/build_mr/tritonserver/install/lib/libtritonserver.so’: No such file or directory
error: build failed
```

可以不用管它，因为后面我们会后手动安装并配置tritonserver。

这里可执行文件和动态库都已经是编好的了，结果存放在/path/server/build_mr/tritonserver/install目录下，该目录结构为:

```
[root@a37cdaad8e41 install]# tree -L 2 -d
.
├── backends
│   ├── distributed_addsub
│   ├── dyna_sequence
│   ├── implicit_state
│   ├── query
│   └── sequence
├── bin
├── include
│   └── triton
├── lib
└── lib64
    ├── cmake
    └── stubs
```

在bin目录下有大量可执行文件，我们要用到的是tritonserver，其它文件的使用，还有待研究，比如multi_server，从名称来看是支持多server的，具体用法后面有时间再挖掘。在lib64目录下，有个libtritonserver.so，是tritonserver工具时要用到的动态库。

# 编译backend

TIS IGIE Backend编译相对比较顺畅，只有一个依赖库rapidjson，在上面编译server时已经安装过了。

下载igie-backend源码，使用:

```
git clone http://bitbucket.iluvatar.ai:7990/scm/psr/tis_igie_backend.git
```

TIS IGIE Backend的部分编译log如下:

```
-- RapidJSON found. Headers: /usr/local/lib64/cmake/RapidJSON/../../../include
-- RapidJSON found. Headers: 
-- Configuring done
-- Generating done
...
[  5%] Built target triton-core-serverstub
[ 16%] Built target triton-common-async-work-queue
[ 36%] Built target triton-backend-utils
[ 47%] Built target triton-igie-backend
[ 52%] Built target triton-common-error
[ 58%] Built target triton-common-logging
[ 63%] Built target triton-common-thread-pool
[ 69%] Built target triton-common-table-printer
[ 75%] Built target gtest
[ 80%] Built target gmock
[ 86%] Built target gmock_main
[ 91%] Built target gtest_main
[100%] Built target triton-json-test
```

编译后后，在build目录下会生成libtriton_igie.so。

# 配置tritonserver

待server和backend都编译完，我们需要将这些编译结果整理到指定的文件夹下，方便调用。

这里我们在triton根目录下，创建个tritonserver目录，分别把igie backend动态库、tritonserver动态库以及tritonserver可执行文件分别放进去，目录结构如下:

```
[root@4bdff501308d tritonserver]# tree
.
├── backends
│   └── igie
│       └── libtriton_igie.so
├── bin
│   └── tritonserver
└── lib
    └── libtritonserver.so
```

这部分copy工作，我已经写成了脚本，位于triton根目录下的deploy.sh，直接运行即可。



# 验证tritonserver

前文开箱测试已经简单演示了如何使用tritonserver，你可以运行tests目录下其它脚本近一步验证。

这里要注意的一点是，在运行run_server.sh启动tritonserver程序时，这时默认使用GPU0，如果你要测试多模型并发推理，需要根据当前环境适当修改可使用的GPU，比如我现在所用的服务器中，0，2，4号显卡可用，于是我在run_server.sh里配置如下:

```
#! /usr/bin/sh

export CUDA_HOME=/opt/sw_home/local/cuda
export CUDA_VISIBLE_DEVICES=0,2,4

TRITON_ROOT=`pwd`

cd ${TRITON_ROOT}/tritonserver/bin/
./tritonserver  --model-repository=${TRITON_ROOT}/models/ \
                --backend-directory=${TRITON_ROOT}/tritonserver/backends/ 
```

# 如何部署模型到tritonserver

你可能更关心的是如何把一个模型部署到tritonserver上，以及如何编写客户端的请求脚本，下面将进行详细的说明。

## 1.编译模型文件

以resnet50模型为例，我们导入其onnx格式文件到IGIE，编译后得到ResNet50_batchsize_16_fp16.so文件(以16batch为例)。

## 2.编写配置文件

配置文件名称为config.pbtxt，该文件描述了当前文件如何部署在服务器上，仍以resnet50为例，配置文件内容为:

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
    count: 1
    kind: KIND_GPU
    gpus: [1]
  }
]
```

解释一下，name即当前模型的名称，可以与1的中*.so文件不同，这个name是服务器加载后显示的模型名称，显示效果如下:

```
+--------------+---------+--------+
| Model        | Version | Status |
+--------------+---------+--------+
| resnet50     | 1       | READY  |
	...
+--------------+---------+--------+
```

backend即当前模型被哪种后端加载，我们知道，tritonserver有很多后端的，这时我们配置为igie，即针对天数显卡的backend。

然后就是Input和output的描述了，这部分一看就懂，不用解释。

最后instance_group项，里面包括三部分，count，kind， gpus，这部分是配置模型并发执行的核心，详细讲一下。

首先kind指明了当前模型在哪种设备上运行，有两种选择(KIND_GPU和KIND_CPU)，这里主要是在GPU上推理的，所以配置成KIND_GPU；gpus项指明了当前模型被加载到哪张显卡上；

count选项代表用当前模型在每个GPU上创建多少个实例(注意是每张显卡)，我们的GPU以及IGIE软件栈是支持多流的，当单个GPU上通过多流的方式加载多个模型，是可以实现各模型的并发执行的；

gpus表示哪些gpu对当前模型可见，我们可以在运行tritonserver时，提前设置一下CUDA_VISIBLE_DEVICES变量，而gpus选项中指定的gpu数量，不能超过CUDA_VISIBLE_DEVICES配置的值。

**实例1:**

下面举个instance_group的例子，其配置如下，这里instance_group只创建一个实例，count=2, gpus使用0和1，那该模型一共会创建4个模型实例，两个运行在gpu0上，两个运行在gpu1上。

```
instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [0, 1]
  }
]
```

当然，这里你需要通过设置CUDA_VISIBLE_DEVICES变量显式地指定一下当前可用显卡，比如:

```
export CUDA_VISIBLE_DEVICES=0,2,4
```

配置好后，启动tritonserver，可以看到Log打印，一共创建了4个模型实例:

```
I0423 07:12:18.454371 78819 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_0 (GPU device 0)
I0423 07:12:18.503551 78819 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_0 (GPU device 1)
I0423 07:12:18.543607 78819 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_1 (GPU device 0)
I0423 07:12:18.567321 78819 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_1 (GPU device 1)
...
```

这里resnet50后缀中，第一个0表示实例id，由于只有一个实例，这个id始终为0，第二个后缀表示实例生成的份数(即count个数)，这里count=2，所以分别生成两份;同时，由于我们指定可用的gpu为0和1，所以，会在0和1号gpu上分别创建同样的实例个数。

**实例2:**

再演示一个多instance_group的情况，配置文件如下:

```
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

这里instance_group里有两个成员，每个成员里要求分别创建2个实例，成员1 中使用gpu0，即在gpu0上生成两个模型实例，同理成员2，最终生成4个模型实例，日志如下:

```
I0424 04:54:40.257282 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_0 (GPU device 0)
I0424 04:54:40.324432 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_1 (GPU device 0)
I0424 04:54:40.379120 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_0 (GPU device 1)
I0424 04:54:40.409731 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_1 (GPU device 1)
```



## 3.指定模型路径

完成以上两步后，需要把模型整理成如下目录格式:

```
[root@4bdff501308d triton]# tree models
models
└── resnet50
    ├── 1
    │   └── ResNet50_batchsize_16_fp16.so
    └── config.pbtxt
```

models目录是存放部署后的所有模型，这里只添加了resnet50一个，在resnet50目录，存放config.pbtxt，在1目录存放so文件，这个1表示模型版本，当然，还可以创建如2、3、4等目录存放不同的版本。

在启动tritonserver程序时，通过--model-repository参数，指定models目录路径，即:

```
cd ${TRITON_ROOT}/tritonserver/bin/
./tritonserver  --model-repository=${TRITON_ROOT}/models/ \
                --backend-directory=${TRITON_ROOT}/tritonserver/backends/ \
                --log-verbose 2
```

# 如何实现tritonserver并发模型执行

并发模型执行(concurrent model execution)是tritonserver的一个重要特性，下面介绍其实现过程。

在多GPU及多流的前提下，通过在server端创建多个独立的模型实例(modelinstance)，客户端通过多线程向服务器提交推理申请，可实现并发模型执行。

首先，我们通过配置文件，指定当前可使用的GPU、每个GPU上的count数量等，这个在上一节配置文件部分已经讲过。然后，客户端创建多线程并发地提交推理请求，可参考./examples/clients/resnet50_concurrent.py脚本实现。

以下server端在GPU0和GPU1上分别创建2个resnet50实例，共4个实例:

```
I0424 04:54:40.257282 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_0 (GPU device 0)
I0424 04:54:40.324432 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_0_1 (GPU device 0)
I0424 04:54:40.379120 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_0 (GPU device 1)
I0424 04:54:40.409731 8706 igie.cc:150] TRITONBACKEND_ModelInstanceInitialize: resnet50_1_1 (GPU device 1)
I0424 04:54:40.441214 8706 model_lifecycle.cc:694] successfully loaded 'resnet50' version 1
```

客户端创建10个线程，同时启动:

```
python3 ${TRITON_ROOT}/src/backend/examples/clients/resnet50_concurrent.py \
        --model-path ${TRITON_ROOT}/models/resnet50/1/ResNet50_batchsize_16_fp16.so \
        --threading-num 10 \
        --model-name resnet50 \
        --input-name input \
        --output-name output \
        --batch-size 16 \
        --data-path ${TRITON_ROOT}/datasets/imagenet/val/n01440764
```

服务器响应日志如下:

```
I0424 06:01:20.933420 72045 http_server.cc:3477] Started HTTPService at 0.0.0.0:8000
I0424 06:01:20.975171 72045 http_server.cc:184] Started Metrics Service at 0.0.0.0:8002
I0424 06:01:28.362560 72045 igie.cc:197] model resnet50, instance resnet50_0_0, executing 1 requests
I0424 06:01:28.384470 72045 igie.cc:197] model resnet50, instance resnet50_0_1, executing 1 requests
I0424 06:01:28.410493 72045 igie.cc:197] model resnet50, instance resnet50_1_1, executing 1 requests
I0424 06:01:28.425481 72045 igie.cc:197] model resnet50, instance resnet50_1_0, executing 1 requests
I0424 06:01:28.895194 72045 igie.cc:197] model resnet50, instance resnet50_0_0, executing 1 requests
I0424 06:01:28.895453 72045 igie.cc:197] model resnet50, instance resnet50_1_0, executing 1 requests
I0424 06:01:28.898425 72045 igie.cc:197] model resnet50, instance resnet50_1_1, executing 1 requests
I0424 06:01:28.898444 72045 igie.cc:197] model resnet50, instance resnet50_0_1, executing 1 requests
I0424 06:01:28.916841 72045 igie.cc:197] model resnet50, instance resnet50_0_0, executing 1 requests
I0424 06:01:28.917132 72045 igie.cc:197] model resnet50, instance resnet50_1_0, executing 1 requests
```

客户端日志如下:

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
client thread 8 run() ...
client thread 6 run() ...
client thread 9 run() ...
client thread 1:get result from resnet50, with version 1, total 1 outputs
client thread 2:get result from resnet50, with version 1, total 1 outputs
client thread 0:get result from resnet50, with version 1, total 1 outputs
client thread 3:get result from resnet50, with version 1, total 1 outputs
client thread 8:get result from resnet50, with version 1, total 1 outputs
client thread 4:get result from resnet50, with version 1, total 1 outputs
client thread 6:get result from resnet50, with version 1, total 1 outputs
client thread 5:get result from resnet50, with version 1, total 1 outputs
client thread 7:get result from resnet50, with version 1, total 1 outputs
client thread 9:get result from resnet50, with version 1, total 1 outputs
All Passed.
```



# Known Issues