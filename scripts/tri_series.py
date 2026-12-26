"""Sequential CPU driver. Never re-use an output prefix."""
import argparse
from itertools import permutations
from pair_series import process


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision",type=int)
    parser.add_argument("prefix")
    parser.add_argument("--smoke",action="store_true")
    x=parser.parse_args()
    for suffix,cycle in [("",None),("_weighted",tuple(permutations((5,15,40))))]:
        if x.smoke:
            process(x.revision,x.prefix+suffix,1058+x.revision,2,2,True,cycle)
        else:
            for seed,num in ((61,120),(62,240)):
                process(x.revision,x.prefix+suffix+str(seed),seed,num,32,False,cycle)
