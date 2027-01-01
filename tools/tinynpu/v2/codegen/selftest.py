"""Host packaging checks, using the same residual classifier as the v1 guide."""

import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from ...v1 import pipeline, selftest, verification
from ..isa import decode
from . import ABI_ID, TARGET, compile_model, convert_package, inspect_package


class PackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        session = tempfile.TemporaryDirectory(prefix="tn2-package-")
        cls.addClassCleanup(session.cleanup)
        cls.root = root = Path(session.name)
        model, calibration, validation = root / "model.onnx", root / "cal.npy", root / "val.npy"
        selftest.make_onnx(model)
        rng = np.random.default_rng(13)
        for path, count in ((calibration, 32), (validation, 3)):
            np.save(path, rng.uniform(-1, 1, (count, 3, 8, 8)).astype(np.float32))
        cls.v1 = root / "v1"
        cls.v2 = root / "v2"
        pipeline.compile_model(model, calibration, cls.v1, validation_path=validation)
        cls.info = compile_model(model, calibration, cls.v2, validation_path=validation)

    def test_compile_and_convert(self):
        converted = self.root / "converted"
        self.assertEqual(convert_package(self.v1, converted), self.info)
        self.assertEqual(inspect_package(converted), self.info)
        plan = json.loads((converted / "plan.json").read_text())
        self.assertEqual((plan["target"], plan["abi"]), (TARGET, ABI_ID))
        self.assertEqual(len(plan["cases"]), 3)
        for case in plan["cases"]:
            name = case["name"]
            cmd = case["cmd"]
            stream = (converted / cmd["file"]).read_bytes()
            source = (self.v1 / cmd["file"]).read_bytes()
            self.assertEqual(decode(stream), source)
            self.assertEqual(case["count"] * 64, len(source))
            self.assertEqual(case["words"] * 4, len(stream))
            self.assertEqual(cmd["length"], len(stream))
            self.assertEqual(cmd["crc"], zlib.crc32(stream))
            self.assertEqual(
                (converted / (name + ".gold")).read_bytes(), (self.v1 / (name + ".gold")).read_bytes()
            )
        self.assertTrue((converted / "v1_accuracy.json").is_file())
        self.assertFalse((converted / "rtl_verification.json").exists())

    def test_reject_wrong_version_and_existing_output(self):
        with self.assertRaises(ValueError):
            verification._load_manifest(self.v2)
        with self.assertRaises(ValueError):
            inspect_package(self.v1)
        for source, output in (
            (self.v2, self.root / "twice"),
            (self.v1, self.v2),
            (self.v1, self.v1 / "nested"),
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                convert_package(source, output)
        self.assertEqual(inspect_package(self.v2), self.info)

    def test_reject_corruption(self):
        broken = self.root / "broken"
        info = convert_package(self.v1, broken)
        command = broken / "model.cmd"
        original = command.read_bytes()
        command.write_bytes(original[:-4])
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            inspect_package(broken)
        command.write_bytes(original)
        plan = broken / "plan.json"
        invalid = json.loads(plan.read_text())
        invalid["cases"][0]["words"] += 1
        plan.write_text(json.dumps(invalid))
        info["artifact_sha256"]["plan.json"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        (broken / "manifest.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "board plan"):
            inspect_package(broken)


if __name__ == "__main__":
    unittest.main()
