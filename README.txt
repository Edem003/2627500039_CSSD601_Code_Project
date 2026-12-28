CSSD 601 - Advanced Computation with Python Programming
Prosper Mawutor, 2627500039

Contents
Python_Take_Home_Exam.ipynb - implementations and recorded results
exam_work.py - reusable functions and command-line runner
primes_worker.py and txn_worker.py - benchmark entry points
data/ghana_network.csv - illustrative graph with synthetic costs
data/transactions_1000000.csv - one million synthetic transactions
data/nsl_kdd/ - destination for the public NSL-KDD files
figures/ - plots from the local run
results.json - recorded measurements

Run from this folder:
  python -m pip install -r requirements.txt
  python -m jupyter notebook Python_Take_Home_Exam.ipynb
Or run:
  python exam_work.py

Question 9 downloads NSL-KDD from the public mirror on first use. The local
run could not reach the download host, so model metrics remain pending.
Use an internet-connected environment to run Question 9. The dataset source
is the Canadian Institute for Cybersecurity, University of New Brunswick.
See https://www.unb.ca/cic/datasets/nsl.html and cite Tavallaee et al. (2009).
The graph weights and financial transactions are synthetic. The graph file is
an export of the deterministic graph generated in exam_work.py.
Timings vary by hardware and operating system. Review before submission.
