from speech_compare.core.config import Settings


def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.whisper_model == "small"
    assert s.language == "zh"
    assert s.provider_timeout == 60.0
    assert s.max_upload_mb == 200


def test_provider_ids_order():
    s = Settings(_env_file=None)
    ids = s.provider_list()
    assert ids[0] == "local_whisper"
    assert "mock" in ids
    assert len(ids) == 6


def test_provider_list_ignores_blank():
    s = Settings(_env_file=None, providers="mock, , local_whisper")
    assert s.provider_list() == ["mock", "local_whisper"]


def test_dirs_created(tmp_dir):
    s = Settings(_env_file=None, data_dir=tmp_dir / "d", whisper_model_dir=str(tmp_dir / "m"))
    s.ensure_dirs()
    assert (tmp_dir / "d" / "uploads").is_dir()
    assert (tmp_dir / "m").is_dir()
