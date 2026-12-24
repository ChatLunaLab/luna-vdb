'use strict'

const TABLE = new Uint32Array(256)
for (let i = 0; i < 256; i += 1) {
  let c = i
  for (let bit = 0; bit < 8; bit += 1) {
    c = (c & 1) !== 0 ? (c >>> 1) ^ 0xedb88320 : c >>> 1
  }
  TABLE[i] = c >>> 0
}

/**
 * Compute IEEE CRC-32 of a Uint8Array / Buffer.
 * @param {Uint8Array} bytes
 * @returns {number}
 */
function crc32(bytes) {
  let crc = 0xffffffff
  for (let i = 0; i < bytes.length; i += 1) {
    crc = TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8)
  }
  return (crc ^ 0xffffffff) >>> 0
}

/**
 * Compute 8-char lowercase hex IEEE CRC-32 of a Uint8Array / Buffer.
 * @param {Uint8Array} bytes
 * @returns {string}
 */
function crc32Hex(bytes) {
  return crc32(bytes).toString(16).padStart(8, '0')
}

module.exports = { crc32, crc32Hex }
