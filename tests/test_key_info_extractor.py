import json

from configs.key_info_config import KeyInfoConfig
from pipeline.stages.key_info_extractor import KeyInfoExtractor


def test_repair_json_string_escapes_bare_newlines_inside_strings():
    extractor = KeyInfoExtractor(
        KeyInfoConfig(extraction_keys=["adresse_livraison"], fill_missing_with_null=False)
    )

    broken = '{"adresse_livraison":"ROUTE DE TETOUAN\nTANGER - MA"}'

    repaired = extractor.repair_json_string(broken)

    assert repaired == '{"adresse_livraison":"ROUTE DE TETOUAN\\nTANGER - MA"}'
    assert json.loads(repaired) == {
        "adresse_livraison": "ROUTE DE TETOUAN\nTANGER - MA"
    }


def test_parse_json_response_repairs_bare_newlines_inside_strings():
    extractor = KeyInfoExtractor(
        KeyInfoConfig(
            extraction_keys=["sender", "adresse_livraison"],
            fill_missing_with_null=False,
        )
    )

    broken = (
        '{"sender":"ALUMINIUM DU MAROC","adresse_livraison":"ROUTE DE TETOUAN\n'
        'TANGER - MA"}'
    )

    parsed = extractor.parse_json_response(broken)

    assert parsed == {
        "sender": "ALUMINIUM DU MAROC",
        "adresse_livraison": "ROUTE DE TETOUAN\nTANGER - MA",
    }
