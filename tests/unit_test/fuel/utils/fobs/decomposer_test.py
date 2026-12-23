# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import OrderedDict
from enum import Enum, IntEnum

import pytest

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.shareable import Shareable, make_copy
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.fobs import lobs
from nvflare.fuel.utils.fobs.datum import Datum, DatumManager, DatumRef
from nvflare.fuel.utils.fobs.decomposer import DictDecomposer, Externalizer, Internalizer, new_empty_container


class DataClass:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __eq__(self, other):
        if not isinstance(other, DataClass):
            return False

        return self.a == other.a and self.b == other.b


class EnumClass(str, Enum):
    A = "foo"
    B = "bar"


class IntEnumClass(IntEnum):
    X = 123
    Y = 456


class DictClass(dict):
    pass


class RequiredArgDict(dict):
    """Dict subclass whose __init__ requires positional args, like the edge SelectionRequest model."""

    def __init__(self, a, b, **kwargs):
        super().__init__()
        self["a"] = a
        self["b"] = b
        if kwargs:
            self.update(kwargs)


class RequiredArgList(list):
    """List subclass whose __init__ requires a positional arg."""

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity


class NoArgTypeErrorDict(dict):
    """Dict subclass whose no-arg constructor raises TypeError internally."""

    def __init__(self):
        raise TypeError("internal constructor bug")


class TestDecomposers:
    def test_generic_dict_class(self):
        fobs.register(DictDecomposer(DictClass))
        data = DictClass()
        data["A"] = 123
        data["B"] = "xyz"
        self._check_decomposer(data, False)

    def test_generic_data_class(self):
        fobs.register_data_classes(DataClass)
        data = DataClass("test", 456)
        self._check_decomposer(data, False)

    def test_generic_str_enum_type(self):
        type_name = "tests.unit_test.fuel.utils.fobs.decomposer_test.EnumClass"
        test_enum = EnumClass.A
        buffer = fobs.dumps(test_enum)
        fobs.reset()
        with pytest.raises(ValueError, match="not allowed"):
            fobs.loads(buffer)

        # Re-add to whitelist after reset so deserialization exercises the whitelist gate.
        fobs.add_type_name_whitelist(type_name)
        new_data = fobs.loads(buffer)
        assert type(test_enum) == type(
            new_data
        ), f"Original type {type(test_enum)} doesn't match new data type {type(new_data)}"
        assert test_enum == new_data, f"Original data {test_enum} doesn't match new data {new_data}"

    def test_generic_int_enum_type(self):
        type_name = "tests.unit_test.fuel.utils.fobs.decomposer_test.IntEnumClass"
        test_enum = IntEnumClass.X
        buffer = fobs.dumps(test_enum)
        fobs.reset()
        with pytest.raises(ValueError, match="not allowed"):
            fobs.loads(buffer)

        # Re-add to whitelist after reset so deserialization exercises the whitelist gate.
        fobs.add_type_name_whitelist(type_name)
        new_data = fobs.loads(buffer)
        assert type(test_enum) == type(
            new_data
        ), f"Original type {type(test_enum)} doesn't match new data type {type(new_data)}"
        assert test_enum == new_data, f"Original data {test_enum} doesn't match new data {new_data}"

    def test_ordered_dict(self):

        test_list = [(3, "First"), (1, "Middle"), (2, "Last")]
        test_data = OrderedDict(test_list)

        buffer = fobs.dumps(test_data)
        fobs.reset()
        new_data = fobs.loads(buffer)
        new_list = list(new_data.items())

        assert test_list == new_list

    def test_externalizer_does_not_mutate_shared_nested_payload(self):
        blob = b"x" * 2048
        list_blob = b"y" * 2048
        nested_list_blob = b"z" * 2048
        source = Shareable({"data": {"blob": blob, "items": [list_blob, {"nested": nested_list_blob}]}})

        first_copy = make_copy(source)
        # Payloads are larger than the 1024-byte threshold, so externalize()
        # must replace them with DatumRefs in the returned tree only.
        Externalizer(DatumManager(1024)).externalize(first_copy)

        assert source["data"]["blob"] == blob
        assert source["data"]["items"][0] == list_blob
        assert source["data"]["items"][1]["nested"] == nested_list_blob
        assert not isinstance(source["data"]["blob"], DatumRef)
        assert not isinstance(source["data"]["items"][0], DatumRef)
        assert not isinstance(source["data"]["items"][1]["nested"], DatumRef)

        second_copy = make_copy(source)
        restored = fobs.loads(fobs.dumps(second_copy, max_value_size=1024))
        assert restored["data"]["blob"] == blob
        assert restored["data"]["items"][0] == list_blob
        assert restored["data"]["items"][1]["nested"] == nested_list_blob

    def test_externalize_dict_subclass_with_required_constructor_args(self):
        # Regression: Externalizer rebuilt containers via type(target)(), which raises TypeError for
        # dict subclasses whose __init__ has required positional args (e.g. edge SelectionRequest).
        nested = RequiredArgDict("n1", "n2")
        source = Shareable({"selection": RequiredArgDict("v1", "v2", nested=nested, blob=b"x" * 2048)})

        externalized = Externalizer(DatumManager(1024)).externalize(source)

        selection = externalized["selection"]
        assert isinstance(selection, RequiredArgDict)
        assert selection["a"] == "v1" and selection["b"] == "v2"
        assert isinstance(selection["nested"], RequiredArgDict)
        assert selection["nested"]["a"] == "n1" and selection["nested"]["b"] == "n2"
        # large payload was replaced with a DatumRef in the returned tree only
        assert isinstance(selection["blob"], DatumRef)
        assert source["selection"]["blob"] == b"x" * 2048

    def test_fobs_round_trip_dict_subclass_with_required_constructor_args(self):
        # Regression: DictDecomposer.recompose must rebuild dict subclasses whose constructors
        # require args without losing the subclass type or its dict contents.
        fobs.register(DictDecomposer(RequiredArgDict))
        source = RequiredArgDict("v1", "v2", nested=RequiredArgDict("n1", "n2"))

        try:
            restored = fobs.loads(fobs.dumps(source))
        finally:
            fobs.reset()

        assert isinstance(restored, RequiredArgDict)
        assert restored["a"] == "v1" and restored["b"] == "v2"
        assert isinstance(restored["nested"], RequiredArgDict)
        assert restored["nested"]["a"] == "n1" and restored["nested"]["b"] == "n2"

    def test_externalize_list_subclass_with_required_constructor_args(self):
        # Regression: same no-arg reconstruction failure for list subclasses.
        items = RequiredArgList(10)
        items.extend(["a", "b"])
        source = Shareable({"items": items})

        externalized = Externalizer(DatumManager(1024)).externalize(source)

        assert isinstance(externalized["items"], RequiredArgList)
        assert externalized["items"].capacity == 10
        assert list(externalized["items"]) == ["a", "b"]

    def test_fobs_round_trip_list_subclass_with_required_constructor_args(self):
        # Regression: preserving the list subclass type must not drop its list contents
        # when FOBS routes the value through DataClassDecomposer.
        items = RequiredArgList(10)
        items.extend(["a", "b"])
        source = Shareable({"items": items})

        restored = fobs.loads(fobs.dumps(source))

        assert isinstance(restored["items"], RequiredArgList)
        assert restored["items"].capacity == 10
        assert list(restored["items"]) == ["a", "b"]

    def test_new_empty_container_does_not_mask_no_arg_constructor_type_error(self):
        # The fallback to __new__ is only for signatures that require init args. TypeErrors raised
        # inside a no-arg constructor should still surface instead of being silently bypassed.
        with pytest.raises(TypeError, match="internal constructor bug"):
            new_empty_container(NoArgTypeErrorDict)

    def test_round_trip_and_non_mutation_for_shareable_dxo_fl_model_with_datums(self, isolated_fobs):
        blob_a = b"a" * 2048
        blob_b = b"b" * 2048
        datum = Datum.blob_datum(b"c" * 2048)

        dxo = DXO(data_kind=DataKind.WEIGHTS, data={"nested": {"a": blob_a, "d": datum}}, meta={"m": blob_b})
        model = FLModel(
            params_type=ParamsType.FULL,
            params={"w": {"inner": blob_a}},
            optimizer_params={"opt": blob_b},
            metrics={"acc": 0.9},
            meta={"d": datum},
        )
        source = Shareable({"dxo": dxo, "model": model})

        restored = fobs.loads(fobs.dumps(source, max_value_size=1024))

        assert source["dxo"].data["nested"]["a"] == blob_a
        assert source["dxo"].data["nested"]["d"] is datum
        assert source["dxo"].meta["m"] == blob_b
        assert source["model"].params["w"]["inner"] == blob_a
        assert source["model"].optimizer_params["opt"] == blob_b
        assert source["model"].meta["d"] is datum

        assert restored["dxo"].data["nested"]["a"] == blob_a
        assert restored["dxo"].data["nested"]["d"].value == datum.value
        assert restored["dxo"].meta["m"] == blob_b
        assert restored["model"].params["w"]["inner"] == blob_a
        assert restored["model"].optimizer_params["opt"] == blob_b
        assert restored["model"].meta["d"].value == datum.value

    def test_externalizer_and_internalizer_handle_cycles(self):
        blob = b"x" * 2048
        cyclic_dict = {"blob": blob}
        cyclic_dict["self"] = cyclic_dict

        cyclic_list = [blob]
        cyclic_list.append(cyclic_list)

        mgr = DatumManager(1024)
        ext = Externalizer(mgr)
        ext_dict = ext.externalize(cyclic_dict)
        ext_list = ext.externalize(cyclic_list)

        assert isinstance(ext_dict["blob"], DatumRef)
        assert ext_dict["self"] is cyclic_dict
        assert cyclic_dict["blob"] == blob

        assert isinstance(ext_list[0], DatumRef)
        assert ext_list[1] is cyclic_list
        assert cyclic_list[0] == blob

        internalizer = Internalizer(mgr)
        assert internalizer.internalize(ext_dict)["blob"] == blob
        assert internalizer.internalize(ext_list)[0] == blob

        with pytest.raises(RuntimeError):
            fobs.dumps(cyclic_dict)

    def test_externalizer_preserves_shared_dag_and_instance_attr_non_mutation(self):
        blob = b"s" * 2048
        shared = {"blob": blob}
        ext = Externalizer(DatumManager(1024)).externalize({"a": shared, "b": shared})
        assert ext["a"] is ext["b"]
        assert isinstance(ext["a"]["blob"], DatumRef)
        assert shared["blob"] == blob

        items = RequiredArgList(4)
        items.append("ok")
        items.extra_blob = blob
        ext_items = Externalizer(DatumManager(1024)).externalize(items)
        assert isinstance(ext_items, RequiredArgList)
        assert ext_items.capacity == 4
        assert list(ext_items) == ["ok"]
        assert isinstance(ext_items.extra_blob, DatumRef)
        assert items.extra_blob == blob

    def test_externalizer_does_not_cache_cyclic_back_edge_nodes_in_memo(self):
        big = b"z" * 2048
        x = {"blob": big}
        y = {"back": x}
        x["y"] = y
        root = {"a": x, "b": y}

        out = Externalizer(DatumManager(1024)).externalize(root)

        assert isinstance(out["a"]["blob"], DatumRef)
        assert isinstance(out["b"]["back"]["blob"], DatumRef)
        assert x["blob"] == big

    def test_serialize_and_deserialize_default_manager_none(self, isolated_fobs):
        big = b"A" * (10 * 1024 * 1024)
        raw = fobs.serialize(Shareable({"big": big}))
        assert len(raw) >= len(big)
        restored = fobs.deserialize(raw)
        assert restored["big"] == big

        with pytest.raises(RuntimeError, match="Datum requires an explicit DatumManager"):
            fobs.serialize(Shareable({"d": Datum.blob_datum(b"hi")}))

    def test_missing_datum_sections_raise_runtime_error(self, isolated_fobs):
        payload = fobs.dumps(Shareable({"big": b"x" * 2048}), max_value_size=1024)
        header = lobs._Header.from_bytes(payload[: lobs.HEADER_LEN])
        main_only = payload[: lobs.HEADER_LEN + header.size]
        main_body = payload[lobs.HEADER_LEN : lobs.HEADER_LEN + header.size]

        with pytest.raises(RuntimeError, match="can't find datum for"):
            lobs.load_from_bytes(main_only)

        with pytest.raises(RuntimeError, match="can't find datum for"):
            fobs.deserialize(main_body)

        plain_payload = fobs.dumps({"big": b"y" * 2048}, max_value_size=1024)
        plain_header = lobs._Header.from_bytes(plain_payload[: lobs.HEADER_LEN])
        plain_main_only = plain_payload[: lobs.HEADER_LEN + plain_header.size]
        with pytest.raises(RuntimeError, match="can't find datum for"):
            lobs.load_from_bytes(plain_main_only)

    def test_datum_manager_post_process_preserves_exception_message(self, monkeypatch):
        def boom(_mgr):
            raise ValueError("specific failure reason")

        monkeypatch.delenv("NVFLARE_SECURE_LOGGING", raising=False)
        mgr = DatumManager()
        mgr.register_post_cb(boom)
        mgr.post_process()
        error = mgr.get_error()
        assert "ValueError" in error
        assert "specific failure reason" in error

        monkeypatch.setenv("NVFLARE_SECURE_LOGGING", "1")
        secure_mgr = DatumManager()
        secure_mgr.register_post_cb(boom)
        secure_mgr.post_process()
        secure_error = secure_mgr.get_error()
        assert "ValueError" in secure_error
        assert "specific failure reason" not in secure_error

    @staticmethod
    def _check_decomposer(data, clear_decomposers=True):

        buffer = fobs.dumps(data)
        if clear_decomposers:
            fobs.reset()
        new_data = fobs.loads(buffer)
        assert type(data) == type(new_data), f"Original type {type(data)} doesn't match new data type {type(new_data)}"
        assert data == new_data, f"Original data {data} doesn't match new data {new_data}"
