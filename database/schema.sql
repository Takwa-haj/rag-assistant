-- ATTENTION : supprime puis recrée la base du projet.
DROP DATABASE IF EXISTS rag_agentic;
CREATE DATABASE rag_agentic CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE rag_agentic;

CREATE TABLE articles (
  id INT PRIMARY KEY,
  titre VARCHAR(200) NOT NULL,
  annee SMALLINT NOT NULL,
  conference VARCHAR(50) NOT NULL,
  url VARCHAR(200) NOT NULL
) ENGINE=InnoDB;

CREATE TABLE modeles (
  id INT PRIMARY KEY,
  article_id INT NOT NULL COMMENT 'article qui rapporte les résultats',
  nom VARCHAR(100) NOT NULL,
  type VARCHAR(50) NOT NULL,
  propose_par_article BOOLEAN NOT NULL COMMENT '0 = méthode de référence',
  FOREIGN KEY (article_id) REFERENCES articles(id)
) ENGINE=InnoDB;

CREATE TABLE resultats (
  id INT PRIMARY KEY,
  modele_id INT NOT NULL,
  jeu_donnees VARCHAR(60) NOT NULL,
  metrique VARCHAR(40) NOT NULL,
  score DECIMAL(5,2) NOT NULL,
  tableau_source VARCHAR(20) NOT NULL,
  UNIQUE (modele_id, jeu_donnees, metrique),
  FOREIGN KEY (modele_id) REFERENCES modeles(id)
) ENGINE=InnoDB;
