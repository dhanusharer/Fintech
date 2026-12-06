import { describe, it, expect } from 'vitest';
import { formatRiskScore, formatINR, getRiskTierBadge, maskPhone, maskName } from '../utils/formatters';

describe('Formatters & Privacy Utilities', () => {
  it('formats risk scores accurately to 4 decimals', () => {
    expect(formatRiskScore(0.9771999)).toBe('0.9772');
    expect(formatRiskScore(0.5)).toBe('0.5000');
    expect(formatRiskScore(undefined)).toBe('0.0000');
  });

  it('formats INR currency correctly', () => {
    expect(formatINR(121811.81)).toContain('1,21,811.81');
    expect(formatINR(0)).toBe('₹0.00');
  });

  it('assigns correct styling and badges to risk tiers', () => {
    const criticalBadge = getRiskTierBadge('CRITICAL');
    expect(criticalBadge.text).toContain('red');

    const highBadge = getRiskTierBadge('HIGH');
    expect(highBadge.text).toContain('orange');

    const medBadge = getRiskTierBadge('MEDIUM');
    expect(medBadge.text).toContain('amber');

    const lowBadge = getRiskTierBadge('LOW');
    expect(lowBadge.text).toContain('emerald');
  });

  it('masks phone numbers and names cleanly', () => {
    const maskedPhone = maskPhone('9876543210');
    expect(maskedPhone).toBe('+91 ******3210');

    const maskedName = maskName('John Doe');
    expect(maskedName).toBe('J*** D**');
  });
});
