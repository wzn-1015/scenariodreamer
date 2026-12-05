import unittest
import torch
from latent_knob import interpolate_latents, optimize_endpoint


class LatentKnobTests(unittest.TestCase):
    def test_endpoints_and_invalid_weight(self):
        a=torch.zeros(2,3);b=torch.ones(2,3)
        torch.testing.assert_close(interpolate_latents(a,b,0),a)
        torch.testing.assert_close(interpolate_latents(a,b,1),b)
        torch.testing.assert_close(interpolate_latents(a,b,.5),b/2)
        with self.assertRaises(ValueError):interpolate_latents(a,b,1.1)

    def test_optimizer_moves_target_under_budget_and_pins_ego(self):
        z=torch.tensor([[0.,0.],[5.,0.],[9.,3.]])
        target=torch.tensor([3.,0.])
        result=optimize_endpoint(z,lambda x:(x,torch.zeros(1,2)),1,target,
                                 steps=50,learning_rate=.1,budget=.8)
        self.assertLess(torch.linalg.norm(result[1]-target),torch.linalg.norm(z[1]-target))
        torch.testing.assert_close(result[0],z[0])
        self.assertLessEqual(float((result-z).square().mean(1).sqrt().max()),.800001)

    def test_zero_budget_leaves_latent_unchanged(self):
        z=torch.tensor([[0.,0.],[5.,0.]])
        result=optimize_endpoint(z,lambda x:(x,torch.zeros(1,2)),1,torch.zeros(2),steps=3,budget=0)
        torch.testing.assert_close(result,z)

    def test_generated_scene_anchor_need_not_be_slot_zero(self):
        z=torch.tensor([[5.,0.],[0.,0.],[9.,3.]])
        result=optimize_endpoint(z,lambda x:(x,torch.zeros(1,2)),0,torch.tensor([3.,0.]),
                                 steps=10,budget=.5,anchor_actor=1)
        torch.testing.assert_close(result[1],z[1])
        self.assertLess(float(result[0,0]),5.)


if __name__=='__main__':unittest.main()
