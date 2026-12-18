from cocksinger.lyrics import classify, normalize_lyrics


def test_common_heading_spellings_map_to_canonical_labels():
    assert classify("Chorus") == "Chorus"
    assert classify("VERSE 2") == "Verse"
    assert classify("pre chorus") == "Pre-Chorus"
    assert classify("Final Chorus x2") == "Chorus"
    assert classify("Guitar Solo") == "Instrumental"
    assert classify("副歌") == "Chorus"


def test_unknown_labels_are_reported_not_guessed():
    assert classify("whispering") is None
    result = normalize_lyrics("[whispering]\nsome words")
    assert result.text == "[whispering]\nsome words"
    assert result.unrecognized == [{"line": 1, "text": "[whispering]"}]


def test_headings_are_rewritten_and_words_are_untouched():
    result = normalize_lyrics(
        "## Verse 1\nmorning light\n\n**PRE-CHORUS**\nholding on\n\n(Chorus)\nsing it out"
    )
    assert result.text == (
        "[Verse]\nmorning light\n\n[Pre-Chorus]\nholding on\n\n[Chorus]\nsing it out"
    )
    assert [c["to"] for c in result.changes] == ["[Verse]", "[Pre-Chorus]", "[Chorus]"]


def test_a_parenthetical_backing_vocal_is_not_a_heading():
    result = normalize_lyrics("[Chorus]\n(oh oh oh)\nsing it out")
    assert "(oh oh oh)" in result.text
    assert not result.unrecognized


def test_already_canonical_lyrics_are_unchanged():
    source = "[Verse]\nline one\n\n[Chorus]\nline two"
    result = normalize_lyrics(source)
    assert result.text == source and not result.changes
