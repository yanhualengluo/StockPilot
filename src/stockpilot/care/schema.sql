CREATE SCHEMA IF NOT EXISTS care;

CREATE TABLE IF NOT EXISTS care.products (
  model text, edition text, name text NOT NULL, category text NOT NULL,
  PRIMARY KEY(model, edition)
);
CREATE TABLE IF NOT EXISTS care.parts (
  code text PRIMARY KEY, name text NOT NULL, aliases text[] NOT NULL,
  instruction text NOT NULL
);
CREATE TABLE IF NOT EXISTS care.bom (
  model text, edition text, code text REFERENCES care.parts, box text NOT NULL,
  pieces integer NOT NULL CHECK(pieces>0),
  PRIMARY KEY(model,edition,code),
  FOREIGN KEY(model,edition) REFERENCES care.products
);
ALTER TABLE care.bom ADD COLUMN IF NOT EXISTS spec jsonb NOT NULL DEFAULT '{}'::jsonb;
CREATE TABLE IF NOT EXISTS care.stock (
  warehouse text, code text REFERENCES care.parts, available integer NOT NULL CHECK(available>=0),
  unit_fen integer NOT NULL CHECK(unit_fen>=0), freight_fen integer NOT NULL CHECK(freight_fen>=0),
  version integer NOT NULL DEFAULT 1, PRIMARY KEY(warehouse,code)
);
CREATE TABLE IF NOT EXISTS care.lines (
  ref text PRIMARY KEY, order_no text NOT NULL, model text NOT NULL, edition text NOT NULL,
  units integer NOT NULL CHECK(units>0), warehouse text NOT NULL,
  FOREIGN KEY(model,edition) REFERENCES care.products
);
CREATE INDEX IF NOT EXISTS care_order_no ON care.lines(order_no);
CREATE TABLE IF NOT EXISTS care.parcels (
  ref text REFERENCES care.lines, box text, tracking text NOT NULL, delivered date,
  PRIMARY KEY(ref,box)
);
CREATE TABLE IF NOT EXISTS care.policy (
  version text PRIMARY KEY, starts date NOT NULL, ends date,
  days integer NOT NULL CHECK(days>=0), CHECK (ends IS NULL OR ends>starts)
);
CREATE TABLE IF NOT EXISTS care.cases (
  id text PRIMARY KEY, ref text NOT NULL REFERENCES care.lines,
  issue text NOT NULL CHECK(issue IN ('missing','wrong')),
  problem text NOT NULL, owner_name text NOT NULL, code text REFERENCES care.parts,
  claimed integer CHECK(claimed>0),
  status text NOT NULL CHECK(status IN
    ('clarify','waiting','review','manual','covered','rejected','allocated','shipped','received','closed')),
  reason text NOT NULL, suggestion jsonb NOT NULL, proposal jsonb,
  revision integer NOT NULL DEFAULT 1, opened date NOT NULL, updated timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS care_history ON care.cases(ref,code);
CREATE TABLE IF NOT EXISTS care.replacements (
  ticket text PRIMARY KEY REFERENCES care.cases, warehouse text NOT NULL, code text NOT NULL,
  qty integer NOT NULL CHECK(qty>0), total_fen bigint NOT NULL CHECK(total_fen>=0),
  approved_by text NOT NULL, approved_on date NOT NULL, tracking text, received_on date,
  FOREIGN KEY(warehouse,code) REFERENCES care.stock
);
CREATE TABLE IF NOT EXISTS care.actions (
  ticket text REFERENCES care.cases, revision integer, actor text NOT NULL,
  status text NOT NULL, reason text NOT NULL, details jsonb, at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY(ticket,revision)
);
CREATE OR REPLACE VIEW care.delivery AS
 SELECT l.*, p.name, p.category, d.delivered
 FROM care.lines l JOIN care.products p USING(model,edition)
 JOIN (SELECT ref, CASE WHEN bool_and(delivered IS NOT NULL) THEN max(delivered) END AS delivered
       FROM care.parcels GROUP BY ref) d USING(ref);

-- One row per purchased line, regardless of parcel, complaint or replacement counts.
CREATE OR REPLACE VIEW care.quality AS
 SELECT d.*, CASE WHEN bool_and(d.delivered IS NOT NULL) OVER w THEN max(d.delivered) OVER w END AS signed,
   coalesce(s.reported,false) AS reported,coalesce(s.missing,false) AS missing,
   coalesce(s.wrong,false) AS wrong, coalesce(s.shipments,0) AS shipments,coalesce(s.fen,0) AS fen
 FROM care.delivery d LEFT JOIN (
   SELECT c.ref, bool_or(c.issue='missing') AS reported,
     bool_or(c.issue='missing' AND r.ticket IS NOT NULL) AS missing,
     bool_or(c.issue='wrong' AND r.ticket IS NOT NULL) AS wrong,
     count(r.ticket) AS shipments, sum(r.total_fen) AS fen
   FROM care.cases c LEFT JOIN care.replacements r ON r.ticket=c.id GROUP BY c.ref
 ) s USING(ref) WINDOW w AS (PARTITION BY order_no);
CREATE OR REPLACE VIEW care.evidence AS
 SELECT t.id,t.ref,t.issue,t.status,t.problem,t.code,t.opened,p.name AS part,
        EXISTS(SELECT FROM care.actions a WHERE a.ticket=t.id AND a.status='waiting') AS waited
 FROM care.cases t LEFT JOIN care.parts p ON t.code=p.code;

-- A part is tied to its purchased edition and box, not to the last box on the order.
CREATE OR REPLACE VIEW care.complaint_checks AS
 SELECT t.id,t.ref,t.code,t.opened,t.status,b.box,p.delivered AS box_signed,
   r.ticket IS NOT NULL AS approved,
   EXISTS(SELECT FROM care.parcels a WHERE a.ref=t.ref AND a.box<>b.box
          AND a.delivered<t.opened) AS other_box_before, part.name AS part
 FROM care.cases t JOIN care.lines l USING(ref)
 LEFT JOIN care.bom b ON (b.model,b.edition,b.code)=(l.model,l.edition,t.code)
 LEFT JOIN care.parts part ON part.code=b.code
 LEFT JOIN care.parcels p ON p.ref=t.ref AND p.box=b.box
 LEFT JOIN care.replacements r ON r.ticket=t.id
 WHERE t.issue='missing';
DO $$ BEGIN
 IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='care_reader') THEN
   CREATE ROLE care_reader NOLOGIN;
 END IF;
END $$;
GRANT care_reader TO CURRENT_USER;
GRANT USAGE ON SCHEMA care TO care_reader;
GRANT SELECT ON care.quality,care.evidence,care.complaint_checks TO care_reader;

-- Historical order data is intentionally excluded from care.quality and all write workflows.
CREATE TABLE IF NOT EXISTS care.olist (
  order_id text PRIMARY KEY,status text NOT NULL,purchased timestamp NOT NULL,
  carrier timestamp,delivered timestamp,expected timestamp NOT NULL
);
CREATE TABLE IF NOT EXISTS care.olist_items (
  order_id text REFERENCES care.olist, item integer, product text NOT NULL,category text NOT NULL,
  PRIMARY KEY(order_id,item)
);
CREATE INDEX IF NOT EXISTS olist_category ON care.olist_items(category,order_id);
ALTER TABLE care.replacements ADD COLUMN IF NOT EXISTS dispatched_on date;
CREATE TABLE IF NOT EXISTS care.carrier_events (
  id text PRIMARY KEY,payload jsonb NOT NULL,actor text NOT NULL,created timestamptz NOT NULL DEFAULT now()
);

-- A reviewed section belongs to just one edition. Imports never replace cited text.
CREATE TABLE IF NOT EXISTS care.guides (
  model text, edition text, source text, page integer CHECK(page>0), section text,
  title text NOT NULL, body text NOT NULL,
  PRIMARY KEY(model,edition,source,page,section),
  FOREIGN KEY(model,edition) REFERENCES care.products
);
CREATE TABLE IF NOT EXISTS care.arrival_watch (
  thread text PRIMARY KEY, ref text NOT NULL REFERENCES care.lines,
  retry_after timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS care_watch_due ON care.arrival_watch(retry_after);

ALTER TABLE care.arrival_watch
  ADD COLUMN IF NOT EXISTS owner_name text,
  ADD COLUMN IF NOT EXISTS session_key text,
  ADD COLUMN IF NOT EXISTS stage text NOT NULL DEFAULT 'waiting',
  ADD COLUMN IF NOT EXISTS boxes text[] NOT NULL DEFAULT '{}',
  ADD COLUMN IF NOT EXISTS turn integer NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS changed timestamptz NOT NULL DEFAULT now();
CREATE INDEX IF NOT EXISTS care_watch_owner ON care.arrival_watch(owner_name,changed DESC);
