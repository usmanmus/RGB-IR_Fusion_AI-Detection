# (copied from densefuse_net.py in the GITHUB: https://github.com/shuangxu96/densefuse_pytorch/blob/master/densefuse_net.py and comments by me)
import torch.nn as nn  # Import PyTorch's neural network module
import torch           # Import base PyTorch library for tensor operations

class Decoder(nn.Module):  # Define the Decoder class, inheriting from nn.Module
    def __init__(self):
        super(Decoder,self).__init__()  # Initialize the parent nn.Module
        self.layers = nn.Sequential()  # Create a container to stack layers sequentially

        self.layers.add_module('Conv2', nn.Conv2d(64,64,3,1,1))  # Conv layer: 64 input & output channels, 3x3 kernel, stride 1, padding 1
        self.layers.add_module('Act2' , nn.ReLU(inplace=True))  # ReLU activation (in-place to save memory)
        self.layers.add_module('Conv3', nn.Conv2d(64,32,3,1,1))  # Reduce channels from 64 to 32
        self.layers.add_module('Act3' , nn.ReLU(inplace=True))  # ReLU activation
        self.layers.add_module('Conv4', nn.Conv2d(32,16,3,1,1))  # Reduce channels from 32 to 16
        self.layers.add_module('Act4' , nn.ReLU(inplace=True))  # ReLU activation
        self.layers.add_module('Conv5', nn.Conv2d(16,1,3,1,1))   # Final conv: reduce to 1 channel (grayscale image)

    def forward(self, x):  # Define forward pass of Decoder
        return self.layers(x)  # Pass input through all layers sequentially


class Encoder(nn.Module):  # Define the Encoder class
    def __init__(self):
        super(Encoder,self).__init__()  # Initialize nn.Module

        self.Conv1 = nn.Conv2d(1,16,3,1,1)  # First conv: from 1 channel to 16, kernel 3x3, stride 1, padding 1
        self.Relu  = nn.ReLU(inplace=True)  # ReLU activation

        self.layers = nn.ModuleDict({  # Define a dictionary of named layers for dense connections
            'DenseConv1': nn.Conv2d(16,16,3,1,1),   # Conv with 16 input/output channels
            'DenseConv2': nn.Conv2d(32,16,3,1,1),   # Conv with 32 input channels (16 from Conv1 + 16 from DenseConv1)
            'DenseConv3': nn.Conv2d(48,16,3,1,1)    # Conv with 48 input channels (concatenation of previous outputs)
        })

    def forward(self, x):  # Define forward pass of Encoder
        x = self.Relu(self.Conv1(x))  # Apply first conv and ReLU
        for i in range(len(self.layers)):  # Iterate through each dense conv layer
            out = self.layers['DenseConv'+str(i+1)](x)  # Apply the corresponding DenseConv
            x = torch.cat([x, out], 1)  # Concatenate the output with input along channel dimension
        return x  # Return the final encoded feature map


class DenseFuseNet(nn.Module):  # Define the full model: Encoder + Decoder
    def __init__(self):
        super(DenseFuseNet,self).__init__()  # Initialize nn.Module
        self.encoder = Encoder()  # Instantiate the Encoder
        self.decoder = Decoder()  # Instantiate the Decoder

    def forward(self,x):  # Define forward pass of DenseFuseNet
        return self.decoder(self.encoder(x))  # Pass input through encoder then decoder