from __future__ import annotations

import copy
import gzip
import hashlib
import json
import struct
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mirage.adapters.deepseek_v41_nvfp4 import (
    MODEL_ID, REVISION, Nvfp4IndexAudit, audit_nvfp4_index,
    collect_nvfp4_expert_grid, inspect_deepseek_v41_nvfp4_experts,
    normalized_nvfp4_inspection, _metadata_inspection,
)
from mirage.adapters.deepseek_v41_fp4 import inspect_deepseek_v41_fp4_experts
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from runtime.experiments.deepseek_v41.nvfp4.source_audit import _range, _download_metadata, main

FIXTURE = Path(__file__).parent / 'fixtures/model_metadata/deepseek-v41-nvfp4-source'


def toy(root, *, change=None, total=None, duplicate=False):
    config = json.loads((FIXTURE / 'config.json').read_bytes())
    config['text_config'].update(hidden_size=64, moe_intermediate_size=32,
                                 num_hidden_layers=1, n_routed_experts=2,
                                 num_experts_per_tok=2)
    (root / 'config.json').write_text(json.dumps(config))
    header, offset = {}, 0
    for expert in range(2):
        for projection, rows, columns in [('w1',32,64),('w2',64,32),('w3',32,64)]:
            for kind, dtype, shape, size in [
                ('weight','U8',[rows,columns//2],rows*columns//2),
                ('weight_scale','F8_E4M3',[rows,columns//16],rows*columns//16),
                ('weight_scale_2','F32',[],4), ('input_scale','F32',[],4)]:
                name=f'layers.0.ffn.experts.{expert}.{projection}.{kind}'
                header[name]={'dtype':dtype,'shape':shape,'data_offsets':[offset,offset+size]}
                offset += size
    if change:
        change(header)
    raw=json.dumps(header,separators=(',',':')).encode()
    if duplicate:
        name=next(iter(header)); raw=raw[:-1]+b','+json.dumps(name).encode()+b':'+json.dumps(header[name]).encode()+b'}'
    shard='model.safetensors'
    (root/shard).write_bytes(struct.pack('<Q',len(raw))+raw+bytes(offset))
    index={'metadata':{'total_size':offset if total is None else total},
           'weight_map':{name:shard for name in header}}
    (root/'model.safetensors.index.json').write_text(json.dumps(index))
    return config


class Nvfp4SourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_two_expert_operand_parser_and_old_importer_rejection(self):
        config=toy(self.root); inspection=inspect_model(self.root,hash_router=False)
        sources=collect_nvfp4_expert_grid(inspection,64,32,1,2)
        self.assertEqual(len(sources),24)
        self.assertEqual({s.role for s in sources}, {f'w{p}.{k}' for p in (1,2,3)
                          for k in ('weight','weight_scale','weight_scale_2','input_scale')})
        with self.assertRaises(MirageError):
            inspect_deepseek_v41_nvfp4_experts(config,inspection,hf_quant_config=json.loads((FIXTURE/'hf_quant_config.json').read_bytes()))
        with self.assertRaises(MirageError):
            inspect_deepseek_v41_fp4_experts(config,inspection)

    def test_wrong_dtype_group_scalar_missing_and_duplicate_rejected(self):
        toy(self.root); inspection=inspect_model(self.root,hash_router=False)
        records=inspection.tensor_records
        mutations=[replace(records[0],dtype='I8'), replace(records[0],shape=(1,)),
                   replace(next(r for r in records if r.name.endswith('weight_scale')),shape=(32,2)),
                   replace(next(r for r in records if r.name.endswith('input_scale')),shape=(1,))]
        for bad in mutations:
            with self.subTest(name=bad.name,dtype=bad.dtype,shape=bad.shape):
                changed=tuple(bad if r.name==bad.name else r for r in records)
                with self.assertRaises(MirageError):
                    collect_nvfp4_expert_grid(replace(inspection,tensor_records=changed),64,32,1,2)
        for changed in [records[:-1],records[:-1]+(records[0],)]:
            with self.assertRaises(MirageError):
                collect_nvfp4_expert_grid(replace(inspection,tensor_records=changed),64,32,1,2)

    def test_audit_accepts_exact_small_inventory_without_correction(self):
        toy(self.root); before=(self.root/'model.safetensors.index.json').read_bytes()
        audit=audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        original=replace(inspect_model(self.root,hash_router=False),model_id='toy',revision='fixture')
        normalized=normalized_nvfp4_inspection(original,audit)
        self.assertEqual(audit.source_layout_sha256,original.layout_sha256)
        self.assertEqual(normalized.indexed_storage_bytes,normalized.observed_storage_bytes)
        self.assertEqual((self.root/'model.safetensors.index.json').read_bytes(),before)

    def test_unpinned_or_unexplained_index_mismatch_rejected(self):
        toy(self.root,total=1)
        with self.assertRaises(MirageError):
            audit_nvfp4_index(self.root,model_id=MODEL_ID,revision=REVISION)

    def test_duplicate_names_extra_gap_overlap_extent_and_unknown_dtype_rejected(self):
        cases=[lambda h: h.update(extra={'dtype':'U8','shape':[1],'data_offsets':[0,1]}),
               lambda h: h[next(iter(h))]['data_offsets'].__setitem__(0,1),
               lambda h: h[next(iter(h))]['data_offsets'].__setitem__(1,999999),
               lambda h: h[next(iter(h))].update(dtype='UNKNOWN')]
        for change in cases:
            toy(self.root,change=change)
            with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        toy(self.root,duplicate=True)
        with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        toy(self.root)
        with (self.root/'model.safetensors').open('ab') as stream: stream.write(b'x')
        with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')

    def test_header_gap_overlap_unmapped_tensor_and_duplicate_index_rejected(self):
        for shift in (-1,1):
            def change(header):
                value=list(header.values())[1]
                value['data_offsets']=[n+shift for n in value['data_offsets']]
            toy(self.root,change=change)
            with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        toy(self.root)
        index_path=self.root/'model.safetensors.index.json'
        index=json.loads(index_path.read_bytes()); name=next(iter(index['weight_map']))
        index['weight_map'].pop(name); index_path.write_text(json.dumps(index))
        with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        toy(self.root)
        raw=index_path.read_text(); name=next(iter(json.loads(raw)['weight_map']))
        raw=raw[:-2]+','+json.dumps(name)+':"model.safetensors"}}'
        index_path.write_text(raw)
        with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id='toy',revision='fixture')

    def test_audit_does_not_verify_or_hash_weight_payloads(self):
        toy(self.root); before=audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        with (self.root/'model.safetensors').open('r+b') as stream:
            stream.seek(-1,2); stream.write(b'x')
        self.assertEqual(audit_nvfp4_index(self.root,model_id='toy',revision='fixture'),before)

    def test_changed_inspection_rejected_even_with_stale_layout(self):
        toy(self.root); audit=audit_nvfp4_index(self.root,model_id='toy',revision='fixture')
        good=replace(inspect_model(self.root,hash_router=False),model_id='toy',revision='fixture')
        for bad in [replace(good,layout_sha256='0'*64), replace(good,indexed_storage_bytes=1),
                    replace(good,tensor_records=good.tensor_records[:-1]),
                    replace(good,tensor_records=(replace(good.tensor_records[0],offset=999),)+good.tensor_records[1:])]:
            with self.assertRaises(MirageError): normalized_nvfp4_inspection(bad,audit)


class Nvfp4FullMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name)
        receipt = json.loads((FIXTURE/'receipt.json').read_bytes())
        for name, identity in receipt['fixture_files'].items():
            item = FIXTURE/name
            raw = gzip.decompress(item.read_bytes()) if item.suffix == '.gz' else item.read_bytes()
            if len(raw) != identity['raw_bytes'] or hashlib.sha256(raw).hexdigest() != identity['raw_sha256']:
                raise ValueError(f'corrupted NVFP4 frozen metadata: {name}')
        for item in FIXTURE.iterdir():
            if item.suffix=='.gz':
                (cls.root/item.stem).write_bytes(gzip.decompress(item.read_bytes()))
            elif item.suffix=='.json': (cls.root/item.name).write_bytes(item.read_bytes())
        headers=cls.root/'headers'; headers.mkdir()
        for name,raw in json.loads((cls.root/'headers.json').read_bytes()).items():
            (headers/name).write_text(raw)
        cls.config=json.loads((cls.root/'config.json').read_bytes())
        cls.quant=json.loads((cls.root/'hf_quant_config.json').read_bytes())
        cls.audit=audit_nvfp4_index(cls.root,model_id=MODEL_ID,revision=REVISION)
        cls.inspection=_metadata_inspection(cls.root,model_id=MODEL_ID,revision=REVISION)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_complete_production_grid_and_pinned_receipt(self):
        before=(self.root/'model.safetensors.index.json').read_bytes()
        audit=self.audit; receipt=json.loads((self.root/'receipt.json').read_bytes())
        self.assertEqual(audit.declared_bytes,510_286_023_000)
        self.assertEqual(audit.observed_bytes,527_273_322_840)
        self.assertEqual(audit.original_index_sha256,receipt['original_index_sha256'])
        self.assertEqual(audit.shard_headers_sha256,receipt['shard_headers_sha256'])
        normalized=normalized_nvfp4_inspection(self.inspection,audit)
        full=inspect_deepseek_v41_nvfp4_experts(self.config,normalized,hf_quant_config=self.quant)
        self.assertEqual(len(full.source_tensors),40*384*12)
        self.assertEqual((self.root/'model.safetensors.index.json').read_bytes(),before)
        self.assertTrue(any('metadata-only' in text for text in normalized.warnings))
        self.assertTrue(any(audit.original_index_sha256 in text for text in normalized.warnings))
        with self.assertRaises(MirageError): inspect_deepseek_v41_fp4_experts(self.config,normalized)

    def test_local_metadata_cli_receipt_does_not_claim_payload_verification(self):
        output=self.root/'output-receipt.json'
        self.assertEqual(main(['--source',str(self.root),'--output',str(output)]),0)
        receipt=json.loads(output.read_bytes())
        self.assertFalse(receipt['payload_verified'])
        self.assertTrue(receipt['metadata_only'])
        self.assertEqual(receipt['observed_bytes'],527_273_322_840)
        original=(self.root/'model.safetensors.index.json').read_bytes()
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            main(['--source',str(self.root),'--output',str(self.root/'model.safetensors.index.json')])
        self.assertEqual((self.root/'model.safetensors.index.json').read_bytes(),original)

    def test_full_pin_rejects_header_index_and_inventory_drift(self):
        header=self.root/'headers/model-00003-of-00048.safetensors.header.json'
        original=header.read_bytes()
        changed=original.replace(b'"U8"',b'"I8"',1)
        self.assertNotEqual(changed,original)
        header.write_bytes(changed)
        try:
            with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id=MODEL_ID,revision=REVISION)
        finally: header.write_bytes(original)
        index=self.root/'model.safetensors.index.json'; original=index.read_bytes()
        index.write_bytes(original+b' ')
        try:
            with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id=MODEL_ID,revision=REVISION)
        finally: index.write_bytes(original)
        quant_path=self.root/'hf_quant_config.json'; original=quant_path.read_bytes()
        quant=copy.deepcopy(self.quant); quant['quantization']['group_size']=32
        quant_path.write_text(json.dumps(quant))
        try:
            with self.assertRaises(MirageError): audit_nvfp4_index(self.root,model_id=MODEL_ID,revision=REVISION)
        finally: quant_path.write_bytes(original)
        normalized=normalized_nvfp4_inspection(self.inspection,self.audit)
        changed=replace(normalized,tensor_records=(replace(normalized.tensor_records[0],offset=123),)+normalized.tensor_records[1:])
        with self.assertRaises(MirageError):
            inspect_deepseek_v41_nvfp4_experts(self.config,changed,hf_quant_config=self.quant)

    def test_quant_metadata_config_and_identity_drift_rejected(self):
        normalized=normalized_nvfp4_inspection(self.inspection,self.audit)
        quant=copy.deepcopy(self.quant); quant['quantization']['group_size']=32
        config=copy.deepcopy(self.config); config['text_config']['hidden_size']=64
        for cfg,inspect,q in [(config,normalized,self.quant),(self.config,normalized,quant),
                              (self.config,replace(normalized,revision='other'),self.quant)]:
            with self.assertRaises(MirageError): inspect_deepseek_v41_nvfp4_experts(cfg,inspect,hf_quant_config=q)
        bad=replace(self.audit,original_index_sha256='0'*64)
        with self.assertRaises(MirageError): normalized_nvfp4_inspection(self.inspection,bad)


class Nvfp4RangeTest(unittest.TestCase):
    def setUp(self):
        self.requests=[]
        self.status=206; self.content_range='bytes 0-7/100'; self.body=b'01234567'
        self.encoding='identity'; self.length='8'
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.requests.append(dict(self.headers))
                self.send_response(owner.status)
                self.send_header('Content-Range',owner.content_range)
                self.send_header('Content-Length',owner.length)
                self.send_header('Content-Encoding',owner.encoding)
                self.end_headers(); self.wfile.write(owner.body)
            def log_message(self,*args): pass
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.url=f'http://127.0.0.1:{self.server.server_port}/model.safetensors'

    def test_exact_range_has_no_token_and_returns_extent(self):
        self.assertEqual(_range(self.url,0,7),(b'01234567',100))
        self.assertEqual(self.requests[0]['Range'],'bytes=0-7')
        self.assertNotIn('Authorization',self.requests[0])

    def test_status_range_extent_encoding_and_length_fail_closed(self):
        for status,content_range,length,body,encoding in [
            (200,'bytes 0-7/100','8',b'01234567','identity'),
            (206,'bytes 1-8/100','8',b'01234567','identity'),
            (206,'bytes 0-7/*','8',b'01234567','identity'),
            (206,'bytes 0-7/7','8',b'01234567','identity'),
            (206,'bytes 0-7/100','7',b'0123456','identity'),
            (206,'bytes 0-7/100','9',b'012345678','identity'),
            (206,'bytes 0-7/100','8',b'01234567','gzip'),
            (206,'bytes 0-7/100','8',b'012','identity')]:
            self.status=status;self.content_range=content_range;self.length=length
            self.body=body;self.encoding=encoding
            with self.subTest(status=status,content_range=content_range,length=length,encoding=encoding):
                with self.assertRaises(MirageError): _range(self.url,0,7)

    def test_range_and_header_cap_before_header_download(self):
        with self.assertRaises(MirageError): _range(self.url,0,8*1024*1024)
        self.assertEqual(self.requests,[])
        quant=(FIXTURE/'hf_quant_config.json').read_bytes()
        objects=[b'{}',quant,b'{"weight_map":{"x":"model.safetensors"}}']
        with tempfile.TemporaryDirectory() as tmp, patch(
            'runtime.experiments.deepseek_v41.nvfp4.source_audit._object',side_effect=objects), patch(
            'runtime.experiments.deepseek_v41.nvfp4.source_audit._range',
            return_value=(struct.pack('<Q',8*1024*1024+1),20*1024*1024)) as request:
            with self.assertRaises(MirageError): _download_metadata(self.url,Path(tmp))
            self.assertEqual(request.call_count,1)

    def test_remote_extent_change_between_ranges_rejected(self):
        quant=(FIXTURE/'hf_quant_config.json').read_bytes()
        objects=[b'{}',quant,b'{"weight_map":{"x":"model.safetensors"}}']
        with tempfile.TemporaryDirectory() as tmp, patch(
            'runtime.experiments.deepseek_v41.nvfp4.source_audit._object',side_effect=objects), patch(
            'runtime.experiments.deepseek_v41.nvfp4.source_audit._range',
            side_effect=[(struct.pack('<Q',2),100),(b'{}',101)]):
            with self.assertRaises(MirageError): _download_metadata(self.url,Path(tmp))
