BASE = "Reson8/Rumble-2-Flash"
REV = "95bd5f9133a2398e5e48a98c089fe48e122bde97"
DATA = "google/fleurs"
DATA_REV = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"  # refs/convert/parquet; regenerated after 2.2, val/test files byte-identical
LANGUAGES = {"cy_gb": "Welsh", "sw_ke": "Swahili"}
CONTROLS = {"en_us": "English", "nl_nl": "Dutch"}
SEED = 2101

# Rumble-2.2
COHERE = {"cohere": ("CohereLabs/cohere-transcribe-2.0", "48365bd792a8542f8a833ee468c261106a9dc80d"),
          "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8")}
YODAS, YODAS_REV = "espnet/yodas2.1", "1b8ee741784192802c676d3a168eb5f6bbda5059"
CV, CV_REV = "fixie-ai/common_voice_17_0", "34f78a43893414e7b6e271ba94c1d5e05f18b239"
RUMBLE21, RUMBLE21_REV = "Lucasgitguy-co/Rumble-2.1", "7b411ba9bb62853cf6be943065b969cade1db3cc"
# FLEURS locale -> (Rumble language name, Cohere/YODAS code). Every Cohere language is also a Rumble language.
COHERE_LANGS = {"ar_eg": ("Arabic", "ar"), "de_de": ("German", "de"), "el_gr": ("Greek", "el"),
                "en_us": ("English", "en"), "es_419": ("Spanish", "es"), "fr_fr": ("French", "fr"),
                "it_it": ("Italian", "it"), "ja_jp": ("Japanese", "ja"), "ko_kr": ("Korean", "ko"),
                "nl_nl": ("Dutch", "nl"), "pl_pl": ("Polish", "pl"), "pt_br": ("Portuguese", "pt"),
                "vi_vn": ("Vietnamese", "vi"), "cmn_hans_cn": ("Chinese", "zh")}
CHARS = {"ja_jp", "ko_kr", "cmn_hans_cn"}
# Languages no new data touches: they show whether the merged LoRA hurts the rest of the model.
CONTROLS22 = {"ru_ru": "Russian", "hi_in": "Hindi", "tr_tr": "Turkish", "sv_se": "Swedish",
              "id_id": "Indonesian", "th_th": "Thai"}
DISTILL = ["ar", "de", "el", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]  # gap check: Cohere 2.0 beats Rumble by >= 1.5 points (en only 0.7)
