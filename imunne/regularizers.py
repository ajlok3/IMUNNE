import numpy as np
import torch
import torch.nn as nn
from torch.linalg import eigh, eig
from torch.nn import MSELoss
from abc import ABC, abstractmethod


class Regularizer(ABC):
    '''
       Generic class for regularizers for compressed sensing.
       CompressedSensing class takes an instance of Regularizer
       class during initialization
    '''
    
    def __init__(self, lmbda=0.001, mode='loss'):
        super(Regularizer, self).__init__()
        self.lmbda = lmbda
        self.mode = mode
        
    def set_lmbda(self, lmbda):
        self.lmbda = lmbda
        
    @abstractmethod
    def loss_fct(self, *args):
        pass
    
class TTV_Regularizer(Regularizer):
    '''
        L1 temporal total variation regularizer (TTV)
    '''
    def loss_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time data on which to apply TTV
        '''
        image = args[0]
        return torch.sum(
                    torch.sqrt(1e-15 + # for stability (otherwise, you get NaN in the loss)
                    torch.sum(
                    torch.view_as_real(image[:-1] - image[1:])**2, dim=-1)))
    
class TV2D_Regularizer(Regularizer):
    '''
        L1 2D spatial total variation regularizer (2D TV)
    '''
    def loss_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time data on which to apply TV2D
        '''
        image = args[0]
        return torch.mean(
                    torch.sqrt(1e-15 + # for stability (otherwise, you get NaN in the loss)
                        torch.sum(
                            torch.view_as_real(image[:,:-1] - image[:,1:])**2, dim=-1))) + torch.sum(
                    torch.sqrt(1e-15 + # for stability (otherwise, you get NaN in the loss)
                        torch.sum(
                            torch.view_as_real(image[:,:,:-1] - image[:,:,1:])**2, dim=-1)))

    
class TPCA_Regularizer(Regularizer):
    '''
        Temporal PCA regularizer
    '''
    def loss_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time data on which to apply temporal PCA
        '''
        image = args[0]
        im_flat = image.reshape(image.shape[0],-1)
        covariance = torch.cov(im_flat)
        _, vec = eig(covariance)
        p_comp = (im_flat.T @ vec).T
        p_comp = p_comp.reshape(image.shape)
        return torch.sum(torch.sqrt(1e-15 + # for stability (otherwise, you get NaN in the loss)
                        torch.sum(
                            torch.view_as_real(p_comp)**2, dim=-1)))
    
    
class L2_Regularizer(Regularizer):
    '''
        L2 loss between two images, input and target
    '''
    def loss_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time input data
            args[1]: target (torch.Tensor): target image
            args[0] and args[1] have same dimensions
        '''
        loss = MSELoss(reduction='mean')
        image = args[0]
        target = args[1]
        return loss(torch.view_as_real(image), torch.view_as_real(target))
    
class DL_Regularizer(Regularizer):
    '''
        L2 loss between two images, DL regularizer and target
    '''
    def __init__(self, cnn, lmbda=0.001, convert=True, mode='loss'):
        super(DL_Regularizer,self).__init__(lmbda=lmbda, mode=mode)
        self.cnn = cnn
        self.convert = convert
        
    def _before_cnn(self, im):
        if im.dtype == torch.real:
            return im
        im = torch.view_as_real(im.squeeze()).permute(3,1,2,0).unsqueeze(0)
        return im

    def _after_cnn(self, im):
        if im.dtype == torch.complex:
            return im
        im = im.squeeze()
        im = im[0] + 1j*im[1]
        im = im.permute(2,0,1).unsqueeze(1)
        return im
    
    def loss_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time input data
        '''
        loss = MSELoss(reduction='sum')
        image = args[0]
        if self.convert:
            
            target = self._after_cnn(self.cnn(self._before_cnn(args[0]))).squeeze()
        else:
            target = self.cnn(args[0]).squeeze()
        return loss(torch.view_as_real(image), torch.view_as_real(target))
    
    def grad_fct(self, *args):
        '''
            args[0]: image (torch.Tensor): 2D + time input data
        '''
        image = args[0]
        # input contrast normalization
        #image = image - image.mean()
        #image = image / image.std()
        
        if self.convert:
            target = self._after_cnn(self.cnn(self._before_cnn(image))).squeeze()
        else:
            target = self.cnn(image.squeeze()).unsqueeze(1)    
        return target
    
    def forward(self, *args):
        return self.loss_fct(*args)
