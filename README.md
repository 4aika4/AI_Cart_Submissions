# AI Cart – odevzdání týmových projektů

**Nejpozději v 16:30** odevzdejte za tým jednu složku se třemi soubory. Vytvořte ji přímo v kořeni tohoto repozitáře a pojmenujte ji podle svého týmu. Pod tímto názvem budete závodit.

## Jak má odevzdání vypadat

Například tým `Apex` odevzdá tyto soubory.

```text
AI_Cart_Submissions/
└── Apex/
    ├── MujMozek.py
    ├── pokus_07.npz
    └── Prezentace.pdf
```

| Soubor | Co má obsahovat |
|---|---|
| Jeden `.py` | Veškerý kód vašeho agenta. Název souboru bez přípony musí přesně odpovídat názvu třídy včetně velikosti písmen. V souboru `MujMozek.py` tedy musí být třída `MujMozek`. |
| Jeden `.npz` | Vybranou sadu parametrů, kterou jste vyzkoušeli s odevzdávaným agentem. Název souboru si zvolte sami. Hra spáruje oba soubory podle společné složky. |
| `Prezentace.pdf` | **Právě jeden snímek** s vysvětlením, jak váš agent funguje, a se jmény všech členů týmu. |

Všechny tři soubory vložte přímo do své týmové složky. Vynechte ZIP, další podsložky, starší modely, tréninkové záznamy i soubory hry. Upravujte pouze složku svého týmu.

## Co uvést na snímku

- **Název týmu a jména a příjmení všech členů.**
- **Jak agent řídí auto.** Jaké vstupy používá a jak z nich určí, kdy přidat plyn, brzdit nebo zatáčet? Ukažte třeba jeho rozhodnutí před zatáčkou.
- **Jak jste nastavili parametry.** Stručně popište, co jste nastavili ručně, co se agent naučil při tréninku a podle čeho jste vybrali finální verzi.

## Kontrola před odevzdáním

1. Restartujte hru. V režimu **Trénuj** vyberte svého agenta a přes **LOAD** načtěte přesně ten soubor `.npz`, který chcete odevzdat.
2. Otevřete **Benchmark**, vymažte pole **Soupiska** a do pole **Ručně** zadejte název třídy a název modelu oddělené dvojtečkou, například `MujMozek:pokus_07.npz`. Spusťte **KONTROLA → START** a ověřte, že agent funguje.
3. Po nahrání na GitHub otevřete svou týmovou složku. Zkontrolujte, že jsou v ní všechny tři soubory a že na jediném snímku PDF nechybí žádný člen týmu.
