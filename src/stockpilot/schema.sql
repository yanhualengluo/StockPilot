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
