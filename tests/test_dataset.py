import unittest
from audit_dataset import family, load_development

class DatasetTests(unittest.TestCase):
    def test_family(self):
        for a,b in [("GPL-3.0","LGPL-2.1"),("Llama-2","Llama-3"),("ODbL-1.0","ODC-By-1.0"),("CC-BY","CC-BY-NC"),("BSD-3-Clause","0BSD"),("OpenRAIL","DeepSeek")]:
            self.assertEqual(family(a),family(b))
    def test_frozen_development(self):
        full,train,val=load_development()
        self.assertEqual((len(full),len(train),len(val)),(440,313,96))
        self.assertEqual(val.label.value_counts().to_dict(),{"condition":40,"limitation":37,"permission":19})

if __name__ == "__main__":
    unittest.main()
