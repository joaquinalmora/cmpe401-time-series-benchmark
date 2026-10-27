"""Cached-report E2E: reject changed NPZ bytes even when predictions still load.
Failures: receipt digest ignored; historical/MiniRocket/FCN branches unchecked;
source evidence altered by verification; invalid report accepted as verified.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reference_report',ROOT/'scripts/report_forda_references.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
cases=[('historical','forda-study-20261015/M','development-predictions.npz'),('minirocket','forda-minirocket-401-20261015/fit','predictions.npz'),('fcn','forda-fcn-401-20261015/fit','selected-predictions.npz')]
checks=[]
for name,relative,filename in cases:
    original=ROOT/'outputs'/relative/filename;original_digest=report.digest(original)
    with tempfile.TemporaryDirectory(prefix='cmpe401-cache-integrity-') as temp:
        base=Path(temp);project=base/'ts';project.mkdir();outputs=project/'outputs';outputs.mkdir()
        (project/'data').symlink_to(ROOT/'data',target_is_directory=True)
        (project/'reports').symlink_to(ROOT/'reports',target_is_directory=True)
        (base/'outputs').symlink_to(ROOT.parent/'outputs',target_is_directory=True)
        target=ROOT/'outputs'/relative
        def mirror(source,dest):
            dest.mkdir()
            for child in source.iterdir():
                next_dest=dest/child.name
                if child.is_dir() and target.is_relative_to(child):mirror(child,next_dest)
                else:next_dest.symlink_to(child,target_is_directory=child.is_dir())
        for child in (ROOT/'outputs').iterdir():
            if child.is_dir() and target.is_relative_to(child):mirror(child,outputs/child.name)
            else:(outputs/child.name).symlink_to(child,target_is_directory=child.is_dir())
        changed=outputs/relative/filename;changed.unlink();changed.write_bytes(original.read_bytes()+b'changed bytes after NPZ archive')
        report.ROOT=project;report.DEST=base/'report'
        try:
            with contextlib.redirect_stdout(io.StringIO()):report.main()
        except AssertionError as error:
            assert 'prediction cache digest' in str(error),str(error)
        else:raise AssertionError('Report accepted changed '+name+' prediction cache')
    assert report.digest(original)==original_digest
    checks.append(name+' cache digest rejected without touching source')
receipt=ROOT/'reports/forda-reference-cache-integrity-e2e.json'
receipt.write_text(json.dumps({'passed':True,'checks':checks,'no_model_execution':True},indent=2)+'\n')
print(receipt)
