import pytest

Image = pytest.importorskip("PIL.Image")

from diffconfig.quality.reference_cache import ReferenceImageCache, image_sha256


def test_reference_cache_manifest_roundtrip(tmp_path):
    cache = ReferenceImageCache(tmp_path / "refs")
    image = Image.new("RGB", (8, 8), color=(20, 40, 60))
    digest = image_sha256(image)

    record = cache.save_image(
        prompt_index=0,
        prompt="a small test image",
        image=image,
        model_id="dummy-model",
        config_key="50|7.5|ddim|fp16|sdpa|512",
        seed=42,
    )
    cache.append_records([record])

    manifest = cache.load_manifest()
    assert manifest.loc[0, "sha256"] == digest
    assert cache.completed_indices() == {0}
    loaded = cache.load_images()
    assert list(loaded) == ["a small test image"]
    assert loaded["a small test image"].size == (8, 8)
