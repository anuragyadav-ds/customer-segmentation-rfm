import unittest
import numpy as np
import pandas as pd
from run import metrics_reg, bootstrap_mae
class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m=metrics_reg([1,2,3],[1,2,3])
        self.assertEqual(m["mae"],0)
        self.assertEqual(m["r2"],1)
    def test_bootstrap_is_reproducible(self):
        a=bootstrap_mae([1,2,3],[1,1,1],n=20)
        self.assertEqual(a,bootstrap_mae([1,2,3],[1,1,1],n=20))
        self.assertLessEqual(a[0],a[1])
    def test_cancelled_transactions_excluded(self):
        from run import clean_transactions
        df=pd.DataFrame({"InvoiceDate":["2011-01-05"]*3,"InvoiceNo":["1","C2","3"],"CustomerID":[10,10,11],"Quantity":[2,2,-1],"UnitPrice":[5,5,5]})
        result=clean_transactions(df)
        self.assertEqual(len(result),1)
        self.assertEqual(result.iloc[0]["gross_sales"],10)
if __name__=="__main__":
    unittest.main()
