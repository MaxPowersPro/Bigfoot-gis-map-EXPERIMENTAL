Yes, that answers it. I'll fold the wind farms into the infrasound count in that box and leave the Regional Intelligence list alone. I'll also change the popups to hover-only, and then answer your library question.

The first two cleanups are done, and the updated `app.py` is attached.

**The one action for you:** upload it to the EXPERIMENTAL repo, replacing the existing file. Its name is:

```
app.py
```

**What changed**
- **Active Sector Records box:** "Infrasound Waves" now counts the infrasound sources plus the wind farms, and the separate "Wind Farms" entry is gone from that box. For West Almond it should read 20 (1 plus 19). The wind farm list in Integrated Regional Intelligence is untouched.
- **Map cards:** each card now appears when you hover and disappears when the cursor leaves. Nothing lingers. Clicking an item still pins its full details in the drawer below the map. Long names now wrap onto two lines instead of being cut off.

**What I tested**
- **Hover, away, and click:** in a real browser, no card showed before hovering, one showed while hovering, and none showed after moving away. Clicking pinned the correct item.
- **Header count:** with my made-up turbines the box counted 1 infrasound source plus 18 wind farms as 19.

**What I didn't test:** touch screens. Phones have no hover, so a tap should show the card and pin the drawer, but I haven't confirmed that.

**Lore and press archives.** I agree on both the casual tone and the thin entries. I haven't read those rows yet. I'd do them in their own session, with every entry rewritten in a plain, encyclopedic voice and tied to a source I can actually open. Anything I can't verify gets flagged rather than guessed.

**Your library and website idea.** It's a good fit, because popups could link to a stable page for each record. Here is how I'd approach it.

- **Start small.** "Any and all" is the end goal, so I'd pilot one region first, such as western New York. That proves the process before it scales.
- **Historic press:** the Library of Congress runs Chronicling America, a free, public-domain newspaper archive with an API. State newspaper archives are another source.
- **Indigenous lore:** the old Bureau of American Ethnology reports are public domain and digitized on Internet Archive, the Biodiversity Heritage Library, HathiTrust, and Project Gutenberg. They were written by outsiders in a colonial setting, so each record should say who recorded the story and when.
- **Ethics:** many stories are not meant for public retelling. The Creative Commons published guidance on Indigenous collections and data in September 2026. The CARE principles and Local Contexts' Traditional Knowledge labels are the standard frameworks. I'd link out to tribally published sources and summarize, not copy sacred material, and invite tribal review.
- **Curation:** each record gets its own page with the claim, the source, the date accessed, an archived copy, the license, and a confidence level. Raw sources stay separate from interpretation.
- **Website:** a static site on GitHub Pages is free and fits one-file-per-record. The app's popups would link to those pages.
- **A limit on my side:** my sandbox can only reach package sites and GitHub, so I can't pull from those archives myself. The harvesting would run as a scheduled job on GitHub, like your monthly BFRO updater.

Before any of that, I'd check the terms of use for the BFRO data your updater collects.

**Next up:** the lore and press rewrite is the natural next session. Tell me in your own words whether you want that first or the library plan.

Sources:
- [Chronicling America API (Library of Congress)](https://www.loc.gov/apis/additional-apis/chronicling-america-api/)
- [Guidance for Indigenous Collections and Data (Creative Commons)](https://creativecommons.org/2026/09/04/guidance-for-indigenous-collections-and-data/)
- [Bureau of American Ethnology annual reports (Biodiversity Heritage Library)](https://biodiversitylibrary.org/item/88524)
- [Bureau of American Ethnology publications (Online Books Page)](https://onlinebooks.library.upenn.edu/webbin/cinfo/arbae)
