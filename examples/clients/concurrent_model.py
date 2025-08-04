#!/usr/bin/env python3
# Copyright 2021, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
import sys 
import argparse
import numpy as np
import pickle
import tempfile
import threading

import tritonclient.http as httpclient
from tritonclientutils import np_to_triton_dtype

from utils import *

class ClientThread(threading.Thread):
    def __init__(self, thread_id, url, model_name, inputs, refered_output):
        threading.Thread.__init__(self)
        self.url = url
        self.thread_id = thread_id
        self.model_name = model_name
        self.inputs = inputs
        self.desired_result = refered_output
        try:
            self.triton_client = httpclient.InferenceServerClient(url=FLAGS.url)
        except Exception as e:
            print("channel creation failed: " + str(e))
            sys.exit(1)
            
    def run(self):
        print("client thread " + str(self.thread_id) + " run() ...")
        response = self.triton_client.infer(self.model_name, self.inputs)
        result_meta = response.get_response()
        print("client thread {}:get result from {}, with version {}, total {} outputs".format(
            self.thread_id,
            result_meta['model_name'],
            result_meta['model_version'],
            len(result_meta['outputs'])))
        
        actual_result = response.as_numpy(FLAGS.output_name)        
        # checking accuracy.
        #print("# All close Asserting:")
        np.testing.assert_allclose(actual_result, desired_result, rtol=1e-1, atol=0, verbose=True)

    
def get_parsed_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-u',
                        '--url',
                        type=str,
                        required=False,
                        default='localhost:8000',
                        help='Inference server URL. Default is localhost:8000.')
    parser.add_argument('--threading-num',
                        type=int,
                        required=False,
                        default=16,
                        help='nums of concurrent clients')
    parser.add_argument('--model-path',
                        type=str,
                        required=True,
                        default='model.so',
                        help='model path')
    parser.add_argument('--model-name',
                        type=str,
                        required=False,
                        default='model',
                        help='model name')
    parser.add_argument('--input-name',
                        type=str,
                        required=False,
                        default='input',
                        help='model input name')
    parser.add_argument('--output-name',
                        type=str,
                        required=False,
                        default='output',
                        help='model input name')
    parser.add_argument('--batch-size',
                        type=int,
                        required=False,
                        default=16,
                        help='model input batch size')
    parser.add_argument('--data-path',
                        type=str,
                        required=True,
                        default='./data',
                        help='model input data path.')
    
    FLAGS = parser.parse_args()
    
    return FLAGS 

def get_baseline_data(FLAGS):
    # prepare model input data.
    input_path = os.path.join(tempfile.gettempdir(), 'resnet50_input.pkl')
    if not os.path.isfile(input_path):
        print("gen input data...")
        image_lists = os.listdir(FLAGS.data_path)
        images = []
        for path in image_lists[:batch_size]:
            path = os.path.join(FLAGS.data_path, path)
            image = image_load(path)
            images.append(image)
        
        images = np.array(images)
        with open(input_path, "wb") as f:
            pickle.dump(images, f)
    else:
        with open(input_path, "rb") as f:
            images = pickle.load(f)
    
    # igie inference result as baseline.
    outputs_path = os.path.join(tempfile.gettempdir(), 'resnet50_result.pkl')
    if not os.path.exists(outputs_path):
        # infer with igie python API
        import tvm 
        from tvm.contrib import graph_executor
        target = tvm.target.iluvatar(model="MR", options="-libs=cudnn,cublas,ixinfer")
        device = tvm.device(target.kind.name, 0)

        lib = tvm.runtime.load_module(FLAGS.model_path)
        module = graph_executor.GraphModule(lib["default"](device))
        module.set_input(FLAGS.input_name, tvm.nd.array(images, device))
        module.run()
        device.sync()
        
        outputs = module.get_output(0).asnumpy()
        with open(outputs_path, "wb") as f:
            pickle.dump(outputs, f)
    else:
        with open(outputs_path, "rb") as f:
            outputs = pickle.load(f)
            
    # print("# Part of desired result:")
    # outputs = outputs.flatten()
    # print(outputs[:20])
    
    return (images, outputs)

if __name__ == '__main__':
    FLAGS = get_parsed_args()
    
    (images, desired_result) = get_baseline_data(FLAGS)
    
    # prepare inputs for all client threadings.
    input_shape = [FLAGS.batch_size, 3, 224, 224]
    inputs = [ httpclient.InferInput(FLAGS.input_name, input_shape, "FP32")]
    inputs[0].set_data_from_numpy(images)

    # create multi-threading.
    clients = []
    for i in range(FLAGS.threading_num):
        clients.append(ClientThread(i, FLAGS.url, FLAGS.model_name, inputs, desired_result))

    for i in range(FLAGS.threading_num):
        clients[i].start()

    for i in range(FLAGS.threading_num):
        clients[i].join()

    print("All Passed.")