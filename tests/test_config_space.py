from diffconfig.config_space import ConfigSpace, HardwareCapability, InferenceConfig, ModelCapability, config_key


def test_proposal_space_size():
    space = ConfigSpace.proposal_default()
    assert space.size == 1344


def test_lcm_filter_for_base_model():
    space = ConfigSpace.proposal_default()
    model = ModelCapability(name="sd15", supports_lcm=False)
    hw = HardwareCapability()
    legal = space.legal_configs(model, hw)
    assert len(legal) == 1008
    assert all(cfg.scheduler != "lcm" for cfg in legal)


def test_encoder_dimension_and_one_hot():
    space = ConfigSpace.proposal_default()
    cfg = space.all_configs()[0]
    vec = space.encode(cfg)
    assert len(vec) == 12
    assert sum(vec[2:6]) == 1.0
    assert sum(vec[6:8]) == 1.0
    assert sum(vec[8:12]) == 1.0


def test_optional_image_size_space_keeps_old_keys_compatible():
    old_cfg = InferenceConfig(10, 7.5, "ddim", "fp16", "sdpa")
    new_cfg = InferenceConfig(10, 7.5, "ddim", "fp16", "sdpa", image_size=512)
    assert config_key(old_cfg) == "10|7.5|ddim|fp16|sdpa"
    assert config_key(new_cfg) == "10|7.5|ddim|fp16|sdpa|512"


def test_image_size_is_encoded_when_present():
    space = ConfigSpace(
        {
            "num_steps": [10, 20],
            "cfg_scale": [5.0, 7.5],
            "scheduler": ["ddim"],
            "dtype": ["fp16"],
            "attn_impl": ["sdpa"],
            "image_size": [384, 512],
        }
    )
    cfg = space.all_configs()[-1]
    assert cfg.image_size == 512
    assert len(space.encode(cfg)) == 6
