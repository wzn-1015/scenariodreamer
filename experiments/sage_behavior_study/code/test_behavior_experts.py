import unittest,copy
import torch
from behavior_lora import adapted_head,adapter_state,merged_head


class ExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);self.base=torch.nn.Sequential(torch.nn.Linear(4,6),torch.nn.Tanh(),torch.nn.Linear(6,3)).eval()
        self.x=torch.randn(5,4)
    def test_zero_adapter_reproduces_reference_and_freezes_backbone(self):
        head=adapted_head(self.base,rank=2,seed=1)
        torch.testing.assert_close(head(self.x),self.base(self.x))
        self.assertTrue(all(not p.requires_grad for n,p in head.named_parameters() if '.base.' in n))
    def test_merge_interpolates_delta_weights_not_bilinear_factors(self):
        real=adapted_head(self.base,rank=2,seed=2);adv=adapted_head(self.base,rank=2,seed=3)
        with torch.no_grad():
            for name,p in real.named_parameters():
                if name.endswith('.B'):p.fill_(.2)
            for name,p in adv.named_parameters():
                if name.endswith('.B'):p.fill_(-.1)
        r,a=adapter_state(real),adapter_state(adv)
        torch.testing.assert_close(merged_head(self.base,r,a,0)(self.x),real(self.x))
        torch.testing.assert_close(merged_head(self.base,r,a,1)(self.x),adv(self.x))
        mid=merged_head(self.base,r,a,.5)
        expected=self.base[0].weight+.5*(r['0.B']@r['0.A'])+.5*(a['0.B']@a['0.A'])
        torch.testing.assert_close(mid[0].weight,expected)
    def test_adapter_can_learn_preference_without_updating_base(self):
        head=adapted_head(self.base,rank=2,seed=2);before=copy.deepcopy(self.base.state_dict())
        opt=torch.optim.Adam([p for p in head.parameters() if p.requires_grad],lr=.05)
        initial=torch.nn.functional.cross_entropy(head(self.x),torch.zeros(5,dtype=torch.long))
        for _ in range(20):
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(head(self.x),torch.zeros(5,dtype=torch.long));loss.backward();opt.step()
        self.assertLess(float(loss),float(initial))
        for key,value in self.base.state_dict().items():torch.testing.assert_close(value,before[key])


if __name__=='__main__':unittest.main()
