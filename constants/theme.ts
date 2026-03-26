// constants/theme.ts
export const theme = {
  colors: {
    bg:            '#0A0E1A',
    bgDeep:        '#060810',
    surface:       '#111827',
    surfaceHigh:   '#1A2235',
    border:        '#1F2937',
    borderHigh:    '#2D3748',
    accent:        '#00D4FF',
    accentDim:     '#00D4FF33',
    real:          '#00FF87',
    realDim:       '#00FF8720',
    fake:          '#FF2D55',
    fakeDim:       '#FF2D5520',
    warning:       '#FFB800',
    warningDim:    '#FFB80020',
    textPrimary:   '#F9FAFB',
    textSecondary: '#9CA3AF',
    textMuted:     '#4B5563',
    textDim:       '#374151',
  },
  fonts: {
    mono:    'SpaceMono',
    display: 'SpaceMono',
    body:    'System',
  },
  radius: {
    xs: 4, sm: 8, md: 12, lg: 20, xl: 28, full: 999,
  },
  spacing: {
    xs: 4, sm: 8, md: 16, lg: 24, xl: 32, xxl: 48,
  },
};

export type Theme = typeof theme;
