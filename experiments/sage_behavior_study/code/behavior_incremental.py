"""Exact causal-prefix/recompute backend for the FROZEN CtRL-Sim transformer.

Return prediction cannot depend on future frames. Updating the current return
token cannot alter past-frame hidden states. Reuse those states to compute
current actions, with checks against the original full-context forward pass.
No context truncation approximation, lower precision or new policy weights.
"""
import torch
from torch_geometric.data import Batch
from behavior_vectorized import VectorizedTargetIntervention


class IncrementalTargetIntervention(VectorizedTargetIntervention):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not hasattr(self.behavior,'_prefix_verified'):self.behavior._prefix_verified=set()
        self.batch_parity_max_error=getattr(self.behavior,'_prefix_error_max',0.)
        self._first_caches=None
    def predict(self,*args,**kwargs):
        self._first_caches=None
        return super().predict(*args,**kwargs)
    def _check_key(self,batch_size,phase):
        if self.behavior.t not in (0,1,15,31,32):
            key=(batch_size,phase,'restored_full_context')
            return key if key not in self.behavior._prefix_verified else None
        return (batch_size,phase,self.behavior.t)
    def _record_error(self,error,key):
        if error>.0005:raise RuntimeError(f'Exact causal backend failed original-model logit check {key}: {error}')
        self.batch_parity_max_error=max(self.batch_parity_max_error,error)
        self.behavior._prefix_error_max=self.batch_parity_max_error
        self.behavior._prefix_verified.add(key)
    def _pack(self,action_features,rtg_features):
        b,a,h=action_features.shape;t=self.behavior.cfg_dataset.train_context_length
        token=min(self.behavior.t,t-1)
        action=self.behavior.model.decoder.predict_action(action_features)
        returns=self.behavior.model.decoder.predict_rtg(rtg_features)
        ap=torch.zeros(b,a,t,action.shape[-1],device=action.device,dtype=action.dtype)
        rp=torch.zeros(b,a,t,returns.shape[-1],device=returns.device,dtype=returns.dtype)
        ap[:,:,token]=action;rp[:,:,token]=returns
        af=torch.zeros(b,t,a,h,device=action.device,dtype=action_features.dtype)
        rf=torch.zeros_like(af);af[:,token]=action_features;rf[:,token]=rtg_features
        self.action_full=af.reshape(b,t*a,h);self.rtg_full=rf.reshape(b,t*a,h)
        return {'action_preds':ap,'rtg_preds':rp}
    def _verify(self,motion_datas,batched):
        token=min(self.behavior.t,self.behavior.cfg_dataset.train_context_length-1)
        key=self._check_key(len(motion_datas),'first')
        if key is None or key in self.behavior._prefix_verified:return
        af,rf=self.action_full,self.rtg_full;maximum=0.
        for bi,md in enumerate(motion_datas):
            gold=self.behavior.model(md.clone().cuda(),eval=True)
            for name in ('action_preds','rtg_preds'):
                maximum=max(maximum,float((gold[name][:,:,token]-batched[name][bi:bi+1,:,token]).abs().max()))
        self.action_full=af;self.rtg_full=rf;self._record_error(maximum,key)
    def _forward(self,items):
        encoder=self.behavior.model.encoder;decoder=self.behavior.model.decoder
        agents=self.behavior.cfg_dataset.max_num_agents;length=self.behavior.cfg_dataset.train_context_length
        token=min(self.behavior.t,length-1);start=token*agents*3;end=(token+1)*agents*3
        outputs=[];action_features=[];rtg_features=[]
        first=self._first_caches is None
        if first:self._first_caches=[]
        for ordinal,offset in enumerate(range(0,len(items),2)):
            chunk=items[offset:offset+2]
            if first:
                batch=Batch.from_data_list(chunk).cuda();scene=encoder(batch,eval=True)
                layers=[];handles=[]
                for layer in decoder.transformer_decoder.layers:
                    if layer.norm_first:raise RuntimeError('Unexpected norm-first decoder architecture')
                    handles.append(layer.register_forward_pre_hook(lambda module,args:layers.append(args[0].detach())))
                try:
                    output=decoder.transformer_decoder(scene['stacked_embeddings'][:,:end],scene['encoder_embeddings'],
                        tgt_mask=decoder.causal_mask[:end,:end].to(batch['agent'].agent_states.device),
                        memory_key_padding_mask=scene['src_key_padding_mask'])
                finally:
                    for handle in handles:handle.remove()
                current=output[:,start:end].reshape(len(chunk),agents,3,-1)
                self._first_caches.append({'batch':batch,'scene':scene,'layers':layers})
            else:
                cache=self._first_caches[ordinal];batch=cache['batch'];scene=cache['scene'];device=scene['stacked_embeddings'].device
                labels=torch.stack([md['agent'].rtgs[0,:,token,0] for md in chunk]).to(device).long()
                timestep=batch['agent'].timesteps[:,:,token,0].long()
                ids=torch.arange(agents,device=device)[None].expand(len(chunk),agents)
                mask=(batch['agent'].rtg_mask[:,:,token,0]*batch['agent'].agent_states[:,:,token,-1]).float()
                embedding=encoder.embed_rtg(encoder.embed_rtg_veh(labels))+encoder.embed_timestep(timestep)+encoder.embed_agent_id(ids)
                embedding=encoder.embed_ln(embedding*mask[:,:,None])
                x=scene['stacked_embeddings'][:,start:end].reshape(len(chunk),agents,3,-1).clone()
                x[:,:,1]=embedding;x=x.reshape(len(chunk),agents*3,-1)
                memory=scene['encoder_embeddings'];padding=scene['src_key_padding_mask']
                causal=decoder.causal_mask[start:end,:end].to(device)
                for layer,past_input in zip(decoder.transformer_decoder.layers,cache['layers']):
                    keys=torch.cat([past_input[:,:start],x],dim=1)
                    attention=layer.self_attn(x,keys,keys,attn_mask=causal,need_weights=False)[0]
                    x=layer.norm1(x+layer.dropout1(attention))
                    attention=layer.multihead_attn(x,memory,memory,key_padding_mask=padding,need_weights=False)[0]
                    x=layer.norm2(x+layer.dropout2(attention))
                    feed=layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
                    x=layer.norm3(x+layer.dropout3(feed))
                if decoder.transformer_decoder.norm is not None:x=decoder.transformer_decoder.norm(x)
                current=x.reshape(len(chunk),agents,3,-1)
            af=current[:,:,1];rf=current[:,:,0]
            # Check action recomputation at startup, full context and the first
            # shifted window, then retain the verification across episodes.
            if not first:
                key=self._check_key(len(chunk),'second')
                if key is not None and key not in self.behavior._prefix_verified:
                    gold=self.behavior.model(Batch.from_data_list(chunk).cuda(),eval=True)
                    action=decoder.predict_action(af);returns=decoder.predict_rtg(rf)
                    error=max(float((gold['action_preds'][:,:,token]-action).abs().max()),
                              float((gold['rtg_preds'][:,:,token]-returns).abs().max()))
                    self._record_error(error,key)
            action_features.append(af);rtg_features.append(rf)
        return self._pack(torch.cat(action_features),torch.cat(rtg_features))
