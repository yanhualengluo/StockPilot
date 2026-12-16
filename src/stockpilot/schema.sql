CREATE SCHEMA IF NOT EXISTS sp;
CREATE TABLE IF NOT EXISTS sp.warehouse(
  code text PRIMARY KEY, name text NOT NULL UNIQUE, region text NOT NULL);
CREATE TABLE IF NOT EXISTS sp.product(
  sku text PRIMARY KEY, name text NOT NULL UNIQUE, category text NOT NULL);
CREATE TABLE IF NOT EXISTS sp.inventory(
  wh text REFERENCES sp.warehouse, sku text REFERENCES sp.product, PRIMARY KEY(wh,sku),
  on_hand integer NOT NULL CHECK(on_hand>=0), reserved integer NOT NULL CHECK(reserved BETWEEN 0 AND on_hand),
  incoming integer NOT NULL DEFAULT 0 CHECK(incoming>=0), safety integer NOT NULL CHECK(safety>=0),
  version integer NOT NULL DEFAULT 1);
CREATE OR REPLACE VIEW sp.stock AS
 SELECT i.*,w.name AS warehouse,w.region,p.name AS product,p.category,
 on_hand-reserved AS available, greatest(0,safety-on_hand+reserved-incoming) AS shortage,
 greatest(0,on_hand-reserved-safety) AS surplus
 FROM sp.inventory i JOIN sp.warehouse w ON i.wh=w.code JOIN sp.product p USING(sku);
DO $$ BEGIN
 IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='stockpilot_reader') THEN
   CREATE ROLE stockpilot_reader NOLOGIN;
 END IF;
END $$;
GRANT stockpilot_reader TO CURRENT_USER;
GRANT USAGE ON SCHEMA sp TO stockpilot_reader;
GRANT SELECT ON sp.stock TO stockpilot_reader;
CREATE TABLE IF NOT EXISTS sp.tasks(
 id text PRIMARY KEY, session text NOT NULL, question text NOT NULL, status text NOT NULL DEFAULT 'running',
 result jsonb NOT NULL DEFAULT '{}', created timestamptz DEFAULT now(), updated timestamptz DEFAULT now());
CREATE INDEX IF NOT EXISTS sp_session ON sp.tasks(session,updated DESC);
CREATE TABLE IF NOT EXISTS sp.transfers(
 id text PRIMARY KEY, task text NOT NULL UNIQUE REFERENCES sp.tasks,
 sku text NOT NULL REFERENCES sp.product, source text NOT NULL REFERENCES sp.warehouse,
 target text NOT NULL REFERENCES sp.warehouse, qty integer NOT NULL CHECK(qty>0),
 revision int NOT NULL, policy text NOT NULL, reviewer text NOT NULL,
 status text NOT NULL CHECK(status IN ('in_transit','received')),
 created timestamptz DEFAULT now(), received timestamptz, CHECK(source<>target));
CREATE TABLE IF NOT EXISTS sp.events(
 id bigserial PRIMARY KEY, transfer text REFERENCES sp.transfers, action text NOT NULL, message text NOT NULL,
 actor text NOT NULL, created timestamptz DEFAULT now(), published boolean NOT NULL DEFAULT false,
 UNIQUE(transfer,action));
CREATE TABLE IF NOT EXISTS sp.notifications(
 event_id bigint PRIMARY KEY REFERENCES sp.events, message text NOT NULL, created timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS sp.offsets(name text PRIMARY KEY, pos text NOT NULL);
ALTER TABLE sp.tasks ADD COLUMN IF NOT EXISTS requester text;
CREATE TABLE IF NOT EXISTS sp.instance(singleton bool PRIMARY KEY CHECK(singleton),tenant text NOT NULL);
CREATE TABLE IF NOT EXISTS sp.approvals(task text REFERENCES sp.tasks,revision integer,stage integer,
    actor text NOT NULL,approved bool NOT NULL,at timestamptz DEFAULT now(),PRIMARY KEY(task,revision,stage));
CREATE TABLE IF NOT EXISTS sp.wms_sync(event_id bigint PRIMARY KEY REFERENCES sp.events, sent timestamptz,
    attempts integer DEFAULT 0,reason text);
