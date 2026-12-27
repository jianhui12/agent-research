import subprocess
import sys

from dav.tau_online import SECOND
from dav.tau_worker import G, M, P, Q


def test_online_transfer_cli():
    info=subprocess.check_output([sys.executable,"-m","dav.tau_online","--help"],text=True)
    assert "--extra" in info and "--freeze" in info
    assert SECOND==dict(same=P,other=G,qwen=Q,mistral=M)
