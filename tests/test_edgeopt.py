import itertools
import unittest
import numpy as np
from edgeopt.instance import generate
from edgeopt.solver import Recourse,oracle,benders
from edgeopt.learning import features,FEATURE_NAMES,greedy_seed,fit,predict_seed
from edgeopt.agent import dispatch,live

class EdgeOptTests(unittest.TestCase):
    def test_reproducible_and_features(self):
        a,b=generate(7),generate(7)
        self.assertTrue(np.array_equal(a.demand,b.demand))
        self.assertTrue(np.array_equal(a.allowed,b.allowed))
        self.assertEqual(features(a).shape,(a.n,len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features(a)).all())

    def test_cut_validity_globally(self):
        a=generate(38,n=5,m=8,s=2)
        rec=Recourse(a);z=np.array([1,0,1,0,1])
        val,c,b,_=rec.eval(z,0)
        self.assertAlmostEqual(c+b@z,val,places=7)
        for x in itertools.product([0,1],repeat=a.n):
            x=np.array(x);v,*_=rec.eval(x,0)
            self.assertLessEqual(c+b@x,v+1e-7)

    def test_benders_and_oracle(self):
        for seed in [17,29,40]:
            with self.subTest(seed=seed):
                a=generate(seed,n=6,m=10,s=3);exact=oracle(a)
                self.assertEqual(exact.status,"optimal")
                for design in ([],[greedy_seed(a)]):
                    r=benders(a,design);self.assertEqual(r.status,"optimal")
                    self.assertAlmostEqual(r.objective,exact.objective,places=6)
                    self.assertLessEqual(r.lower_bound,r.objective+1e-6)
                    self.assertLessEqual(r.gap,1e-7)
                    self.assertTrue(all(x["upper_bound"]+1e-6>=x["lower_bound"] for x in r.trace))

    def test_oracle_matches_enumeration(self):
        a=generate(611,n=4,m=6,s=2);rec=Recourse(a)
        optimum=min(rec.all(np.array(x))[0] for x in itertools.product([0,1],repeat=a.n))
        self.assertAlmostEqual(oracle(a).objective,optimum,places=7)

    def test_ml_seed_binary_and_exact(self):
        train=[generate(i,n=5,m=8,s=2) for i in range(50,55)]
        model=fit(train,[oracle(i) for i in train])
        a=generate(1234,n=6,m=9,s=3);x,p=predict_seed(model,a)
        self.assertTrue(np.isin(x,[0,1]).all());self.assertTrue(((p>=0)&(p<=1)).all())
        self.assertAlmostEqual(benders(a,[x]).objective,oracle(a).objective,places=6)

    def test_agent_validation(self):
        for name,args in [("shell",{"command":"ls"}),
                          ("inspect_instance",{"seed":1,"n":999,"m":8,"s":2}),
                          ("inspect_instance",{"seed":1,"n":5,"m":8,"s":2,"path":"/tmp"})]:
            with self.assertRaises(ValueError):dispatch(name,args)
        self.assertEqual(dispatch("inspect_instance",{"seed":1,"n":5,"m":8,"s":2})["candidate_sites"],5)

    def test_agent_tool_roundtrip_mock_only(self):
        response=[{"role":"assistant","content":None,"tool_calls":[{"id":"test_call","type":"function","function":{"name":"inspect_instance","arguments":'{"seed":1,"n":5,"m":8,"s":2}'}}]},
                  {"role":"assistant","content":"The synthetic instance contains 5 candidate sites."}]
        def mock(messages,tools):
            if len(response)==1:self.assertEqual(messages[-1]["role"],"tool")
            return response.pop(0)
        ans=live("Inspect","mock","","",responder=mock)
        self.assertEqual(len(ans["tool_trace"]),1)
        self.assertEqual(ans["tool_trace"][0]["output"]["candidate_sites"],5)

if __name__=="__main__":unittest.main()
