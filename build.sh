#! /usr/bin/sh
# Copyright (c) 2025, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

set -e

if [ ! -d "build" ]; then
        mkdir build
fi
CMAKE_C_COMPILER=${CMAKE_C_COMPILER:-/usr/local/corex/bin/clang}
CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER:-/usr/local/corex/bin/clang++}
IGIE_HOME=${IGIE_HOME:-/usr/local/corex/lib64/python3/dist-packages/tvm}

CUDA_HOME=/usr/local/corex

cd build 
# you can change IGIE_HOME in you need.
# cmake   -DCMAKE_C_COMPILER=/opt/rh/devtoolset-7/root/usr/bin/gcc \
#         -DCMAKE_CXX_COMPILER=/opt/rh/devtoolset-7/root/usr/bin/g++ \
cmake   -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} \
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} \
        -DCMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS} -w" \
        -DTRITON_ENABLE_GPU=ON \
        -DTRITON_ENABLE_STATS=ON \
        -DTRITON_BACKEND_REPO_TAG=r22.12 \
        -DTRITON_COMMON_REPO_TAG=r22.12 \
        -DTRITON_CORE_REPO_TAG=r22.12 \
        -DIGIE_HOME=${IGIE_HOME} \
        -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/corex \
        ..

make -j 128
