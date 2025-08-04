# 编译说明
在《play_TIS_from_scratch.md》中，有说明编译tis_igie_backend时的相关依赖安装。
这里另外再强调一点，由于tis_igie_backend在编译时会用到TIS官方[backend](https://github.com/triton-inference-server/backend.git)，该库里cmakelist.txt是针对NV的GPU架构写的编译脚本，在天数的环境中会有编译报错，因此需要clone完该仓库后，手动修改一下该文件，在约113行，把如下代码
```
  cuda_add_library(
    kernel-library-new
    src/kernel.cu src/kernel.h
    OPTIONS -arch compute_53
    OPTIONS -code compute_53,sm_53,sm_60,sm_61,sm_62,sm_70,sm_72,sm_75
    OPTIONS -Xcompiler ${HOST_COMPILER_FLAGS}
  )
```

修改成
```
  cuda_add_library(
    kernel-library-new
    src/kernel.cu src/kernel.h
    OPTIONS --cuda-gpu-arch=ivcore11
  )
```