#!/usr/bin/env python3
"""Check metadata-only model alignment and refusal to overwrite inputs."""
import hashlib
from pathlib import Path
import sys
import tempfile
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tools/checkpoint_conversion'))
from align_reference_constants import align
from reference_constants import CONSTANT_SETS
from so3lr_native_format import read_native_model

source=root/'models/so3lr.so3lr'
before=hashlib.sha256(source.read_bytes()).hexdigest()
original,payload=read_native_model(source)
with tempfile.TemporaryDirectory(prefix='so3lr-constants-test-') as temp:
    output=Path(temp)/'aligned.so3lr'
    align(source,output,'jax-ase')
    aligned,new_payload=read_native_model(output)
    assert aligned['physical_constants_convention']=='jax-ase'
    assert set(aligned['architecture'])==set(original['architecture'])
    assert payload==new_payload and aligned['tensors']==original['tensors']
    for key,value in CONSTANT_SETS['jax-ase'].items():
        assert aligned['architecture'][key]==value
    for target in (source,output):
        try:
            align(source,target,'jax-ase')
        except ValueError:
            pass
        else:
            raise AssertionError('overwrite was not rejected')
assert hashlib.sha256(source.read_bytes()).hexdigest()==before
print('SO3LR_MODEL_CONSTANTS_TEST=PASS')
