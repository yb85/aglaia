-- Aglaïa: per-scan PDF scale factor (added 2026-12-08, #217)
--
-- A scanned PDF places each page image in a page box whose size often comes
-- from a producer default (72 or 96 points per pixel), so the box says nothing
-- physical. Import renders such a page at the NATIVE density of its image and
-- stamps the true DPI; the link between the two is one factor per file:
--
--   source_scale  k = true pixels per inch ÷ box pixels per inch
--                 NULL = 1 (born-digital PDF, box trusted; capture; image)
--
-- `rerender_pdf_sources` (Fix input DPI) needs it to render a page again at
-- the right box density.

ALTER TABLE scans ADD COLUMN source_scale REAL;
