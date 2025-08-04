#!/usr/bin/env python
# Copyright 2021, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import numpy as np
import sys 

import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-u',
                        '--url',
                        type=str,
                        required=False,
                        default='localhost:8000',
                        help='Inference server URL. Default is localhost:8000.')
    FLAGS = parser.parse_args()

    # For the HTTP client, need to specify large enough concurrency to
    # issue all the inference requests to the server in parallel. For
    # this example we want to be able to send 2 requests concurrently.
    try:
        concurrent_request_count = 2
        triton_client = httpclient.InferenceServerClient(
            url=FLAGS.url, concurrency=concurrent_request_count)
    except Exception as e:
        print("channel creation failed: " + str(e))
        sys.exit(1)

    # ==================== case1 ====================
    # model's max_batch_size=16, input0 + input1 total 11 batch < max_batch_size
    # so, these 2 requests to be batched within Triton and sent to
    # the backend as a single batch.
    print("\033[45m run case 1.\033[0m")
    async_requests = []
    
    input0_shape = [5, 3, 224, 224]
    input0_data = np.random.uniform(0, 1, size=input0_shape).astype(np.float32)
    print('Sending request to batching model: input = {} ...'.format(input0_data.flatten()[:5]))
    inputs = [ httpclient.InferInput('input', input0_shape, "FP32") ]
    inputs[0].set_data_from_numpy(input0_data)
    async_requests.append(triton_client.async_infer('resnet50', inputs))

    input1_shape = [6, 3, 224, 224]
    input1_data = np.random.uniform(0, 1, size=input1_shape).astype(np.float32)
    print('Sending request to batching model: input = {} ...'.format(input1_data.flatten()[:5]))
    inputs = [ httpclient.InferInput('input', input1_shape, "FP32") ]
    inputs[0].set_data_from_numpy(input1_data)
    async_requests.append(triton_client.async_infer('resnet50', inputs))

    for async_request in async_requests:
        # Get the result from the initiated asynchronous inference
        # request. This call will block till the server responds.
        result = async_request.get_result()
        print('Response: {}'.format(result.get_response()))
        print('OUTPUT = {} ...'.format(result.as_numpy('output').flatten()[:5]))

    # ==================== case2 ====================
    # model's max_batch_size=16, input0 + input1 total 21 batch > max_batch_size
    # which can be batched, so, server will treat them one by one.
    print("\033[45m run case 2.\033[0m")
    async_requests = []
    
    input0_shape = [6, 3, 224, 224]
    input0_data = np.random.uniform(0, 1, size=input0_shape).astype(np.float32)
    print('Sending request to batching model: input = {} ...'.format(input0_data.flatten()[:5]))
    inputs = [ httpclient.InferInput('input', input0_shape, "FP32") ]
    inputs[0].set_data_from_numpy(input0_data)
    async_requests.append(triton_client.async_infer('resnet50', inputs))

    input1_shape = [15, 3, 224, 224]
    input1_data = np.random.uniform(0, 1, size=input1_shape).astype(np.float32)
    print('Sending request to batching model: input = {} ...'.format(input1_data.flatten()[:5]))
    inputs = [ httpclient.InferInput('input', input1_shape, "FP32") ]
    inputs[0].set_data_from_numpy(input1_data)
    async_requests.append(triton_client.async_infer('resnet50', inputs))

    for async_request in async_requests:
        # Get the result from the initiated asynchronous inference
        # request. This call will block till the server responds.
        result = async_request.get_result()
        print('Response: {}'.format(result.get_response()))
        print('OUTPUT = {} ...'.format(result.as_numpy('output').flatten()[:5]))