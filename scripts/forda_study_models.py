"""Frozen M/P/A/AP builders; no dataset loading or training orchestration."""
import keras
from keras import layers
import numpy as np

ARMS=('M','P','A','AP')
ARCHITECTURE={'arms':list(ARMS),'input_shape':[500,1],'projection_features':32,'blocks':2,
 'attention_heads':2,'attention_key_dim':16,'pointwise_hidden':64,'feed_forward_hidden':64,
 'normalization':'pre-norm across32features, epsilon1e-6','encoder_dropout':.1,
 'head_hidden':128,'head_dropout':.4,'classes':2,'position':'fixed sinusoidal, scale1, P/AP only',
 'head_pooling':'time-axis global average for P/A/AP; flatten for M',
 'residual_order':'norm1 -> attention/pointwise -> dropout -> add; norm2 -> FF -> dropout -> add'}


@keras.saving.register_keras_serializable(package='CMPE401')
class FixedPosition(layers.Layer):
 def __init__(self,length=500,width=32,scale=1.,**kwargs):
  super().__init__(**kwargs);self.length=length;self.width=width;self.scale=scale
  position=np.arange(length,dtype=np.float64)[:,None]
  frequency=np.exp(np.arange(0,width,2,dtype=np.float64)*(-np.log(10000.)/width))
  encoding=np.zeros((length,width),dtype=np.float32)
  encoding[:,0::2]=np.sin(position*frequency);encoding[:,1::2]=np.cos(position*frequency)
  self.encoding=encoding
 def call(self,inputs):return inputs+self.scale*keras.ops.convert_to_tensor(self.encoding,dtype=inputs.dtype)
 def get_config(self):return {**super().get_config(),'length':self.length,'width':self.width,'scale':self.scale}


def build_model(arm,seed=401):
 """Build one frozen arm, sharing corresponding seeded initializations.

 P/A/AP projection, FF, norms and heads share initial tensors. A/AP also
 share attention tensors and dropout seeds. M has a different hidden input
 dimension; only its output head is directly shape-compatible. No data is read.
 """
 if arm not in ARMS:raise ValueError(f'Unknown arm {arm!r}; expected {ARMS}')
 keras.utils.set_random_seed(seed)
 def dense(units,name,offset,activation=None):
  return layers.Dense(units,activation=activation,name=name,kernel_initializer=keras.initializers.GlorotUniform(seed=seed+offset),bias_initializer='zeros')
 inputs=keras.Input((500,1),name='signal')
 if arm=='M':x=layers.Flatten(name='flatten')(inputs)
 else:
  x=dense(32,'projection',10)(inputs)
  if arm in ('P','AP'):x=FixedPosition(name='fixed_position')(x)
  for block in range(2):
   prefix=f'block{block}';offset=100+block*100
   normalized=layers.LayerNormalization(axis=-1,epsilon=1e-6,name=prefix+'_norm1')(x)
   if arm in ('A','AP'):
    attention=layers.MultiHeadAttention(num_heads=2,key_dim=16,dropout=.1,seed=seed+offset,name=prefix+'_attention')
    branch=attention(normalized,normalized)
    # Distinct deterministic Q/K/V/output kernels, identical between A and AP.
    for index,variable in enumerate(attention.trainable_variables):
     if 'kernel' in variable.path:variable.assign(keras.initializers.GlorotUniform(seed=seed+offset+index+1)(variable.shape,dtype=variable.dtype))
    branch=layers.Rescaling(1.,name=prefix+'_attention_output')(branch)
   else:
    branch=dense(64,prefix+'_token_hidden',offset+1,'relu')(normalized)
    branch=layers.Dropout(.1,seed=seed+offset+2,name=prefix+'_token_dropout')(branch)
    branch=dense(32,prefix+'_token_output',offset+3)(branch)
   branch=layers.Dropout(.1,seed=seed+offset+20,name=prefix+'_branch_dropout')(branch)
   x=layers.Add(name=prefix+'_residual1')([x,branch])
   branch=layers.LayerNormalization(axis=-1,epsilon=1e-6,name=prefix+'_norm2')(x)
   branch=dense(64,prefix+'_ff_hidden',offset+30,'relu')(branch)
   branch=layers.Dropout(.1,seed=seed+offset+31,name=prefix+'_ff_dropout')(branch)
   branch=dense(32,prefix+'_ff_output',offset+32)(branch)
   branch=layers.Dropout(.1,seed=seed+offset+33,name=prefix+'_ff_output_dropout')(branch)
   x=layers.Add(name=prefix+'_residual2')([x,branch])
  x=layers.GlobalAveragePooling1D(data_format='channels_last',name='time_average')(x)
 x=dense(128,'head_hidden',500,'relu')(x)
 x=layers.Dropout(.4,seed=seed+501,name='head_dropout')(x)
 output=dense(2,'class_output',502,'softmax')(x)
 return keras.Model(inputs,output,name=f'forda_study_{arm}')
